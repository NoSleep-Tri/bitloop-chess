// bitloop_engine.cpp — Zero-Dependency C++17 BitLoop-Chess Engine & Benchmark
// Reuses SIMD I2 kernels, AlignedVec, ThreadPool, fast_exp_avx2 from bl_lang.hpp.
//
// Modes:
//   ./bitloop_engine --bench [threads]
//   ./bitloop_engine --uci <model.bl15> [--elo 2500] [--human-pacing]
//   ./bitloop_engine --predict-opp <model.bl15> --elo <600..2500> --moves "e2e4 e7e5 ..."

#include "bl_lang.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace bitloop {

struct HybridBlock {
    bool is_gqa = false;
    int32_t d_model = 0, d_ff = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0;
    std::vector<float> norm_attn, norm_ffn, rel_bias;
    BitLinear w_q, w_k, w_v, w_o, w_gate_alpha;
    BitLinear w_ff_gate, w_ff_up, w_ff_down;

    void init_random(bool gqa, const ModelConfig& cfg, uint32_t seed) {
        is_gqa = gqa;
        d_model = cfg.d_model;
        d_ff = cfg.d_ff;
        n_heads = cfg.n_heads;
        n_kv_heads = cfg.n_kv_heads;
        head_dim = cfg.head_dim();
        norm_attn.assign(d_model, 1.0f);
        norm_ffn.assign(d_model, 1.0f);
        int32_t kv_dim = is_gqa ? (n_kv_heads * head_dim) : d_model;
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> dist(-1, 1);
        auto rand_bl = [&](BitLinear& bl, int32_t in_d, int32_t out_d) {
            std::vector<int8_t> raw(static_cast<size_t>(out_d) * in_d);
            for (auto& w : raw) w = static_cast<int8_t>(dist(rng));
            bl.pack_from_ternary(raw.data(), in_d, out_d, 0.04f);
        };
        rand_bl(w_q, d_model, d_model);
        rand_bl(w_k, d_model, kv_dim);
        rand_bl(w_v, d_model, kv_dim);
        rand_bl(w_o, d_model, d_model);
        if (!is_gqa) rand_bl(w_gate_alpha, d_model, d_model);
        rand_bl(w_ff_gate, d_model, d_ff);
        rand_bl(w_ff_up, d_model, d_ff);
        rand_bl(w_ff_down, d_ff, d_model);
    }

    bool read_bl15(std::istream& is, bool gqa, const ModelConfig& cfg) {
        is_gqa = gqa;
        d_model = cfg.d_model;
        d_ff = cfg.d_ff;
        n_heads = cfg.n_heads;
        n_kv_heads = cfg.n_kv_heads;
        head_dim = cfg.head_dim();
        rel_bias.clear();
        if (!read_f32_vec(is, norm_attn) || !read_f32_vec(is, norm_ffn)) return false;
        if (!w_q.read_bin(is) || !w_k.read_bin(is) || !w_v.read_bin(is) || !w_o.read_bin(is)) return false;
        if (!is_gqa && !w_gate_alpha.read_bin(is)) return false;
        if (!w_ff_gate.read_bin(is) || !w_ff_up.read_bin(is) || !w_ff_down.read_bin(is)) return false;
        return true;
    }

    bool read_bl18(std::istream& is, bool gqa, const ModelConfig& cfg) {
        is_gqa = gqa;
        d_model = cfg.d_model;
        d_ff = cfg.d_ff;
        n_heads = cfg.n_heads;
        n_kv_heads = cfg.n_kv_heads;
        head_dim = cfg.head_dim();
        if (!read_f32_vec(is, norm_attn) || !read_f32_vec(is, norm_ffn)) return false;
        if (is_gqa) {
            if (!read_f32_vec(is, rel_bias)) return false;
            if (rel_bias.size() != static_cast<size_t>(n_heads) * 15 * 15) return false;
        } else {
            rel_bias.clear();
        }
        if (!w_q.read_bin_1b(is) || !w_k.read_bin_1b(is) || !w_v.read_bin_1b(is) || !w_o.read_bin_1b(is)) return false;
        if (!is_gqa && !w_gate_alpha.read_bin_1b(is)) return false;
        if (!w_ff_gate.read_bin_1b(is) || !w_ff_up.read_bin_1b(is) || !w_ff_down.read_bin_1b(is)) return false;
        return true;
    }

    size_t weight_bytes() const {
        size_t total = w_q.memory_bytes() + w_k.memory_bytes() + w_v.memory_bytes() + w_o.memory_bytes() +
                       w_ff_gate.memory_bytes() + w_ff_up.memory_bytes() + w_ff_down.memory_bytes();
        if (!is_gqa) total += w_gate_alpha.memory_bytes();
        return total;
    }
};

struct LayerState {
    bool is_gqa = false;
    std::vector<float> gla_state, k_cache, v_cache;
    int32_t window_size = 1024, kv_dim = 256;

    void init(bool gqa, const ModelConfig& cfg) {
        is_gqa = gqa;
        window_size = cfg.window_size;
        kv_dim = cfg.n_kv_heads * cfg.head_dim();
        if (!is_gqa) {
            gla_state.assign(static_cast<size_t>(cfg.n_heads) * cfg.head_dim() * cfg.head_dim(), 0.0f);
            k_cache.clear();
            v_cache.clear();
        } else {
            gla_state.clear();
            k_cache.assign(static_cast<size_t>(window_size) * kv_dim, 0.0f);
            v_cache.assign(static_cast<size_t>(window_size) * kv_dim, 0.0f);
        }
    }

    void reset() {
        if (!gla_state.empty()) std::fill(gla_state.begin(), gla_state.end(), 0.0f);
        if (!k_cache.empty()) std::fill(k_cache.begin(), k_cache.end(), 0.0f);
        if (!v_cache.empty()) std::fill(v_cache.begin(), v_cache.end(), 0.0f);
    }

    void copy_prefix_from(const LayerState& src, int32_t prefix_len) {
        if (!is_gqa) {
            gla_state = src.gla_state;
        } else {
            size_t n = static_cast<size_t>(std::min(prefix_len, window_size)) * kv_dim;
            std::memcpy(k_cache.data(), src.k_cache.data(), n * sizeof(float));
            std::memcpy(v_cache.data(), src.v_cache.data(), n * sizeof(float));
        }
    }

    size_t state_bytes() const {
        return (gla_state.size() + k_cache.size() + v_cache.size()) * sizeof(float);
    }
};

struct Workspace {
    int32_t max_batch = 0, d_pad = 0, ff_pad = 0;
    AlignedVec<float> x, e_anchor, inj_buf, prev_x, xn;
    AlignedVec<float> q, k, v, alpha, attn_out, o_proj, f_gate, f_up, scores;
    AlignedVec<int8_t> qx;
    AlignedVec<int32_t> x_sums;
    AlignedVec<float> x_scales;

    void ensure(const ModelConfig& cfg, int32_t B) {
        if (B <= max_batch) return;
        max_batch = B;
        d_pad = ((cfg.d_model + 127) / 128) * 128;
        ff_pad = ((cfg.d_ff + 127) / 128) * 128;
        size_t max_pad = static_cast<size_t>(std::max(d_pad, ff_pad));
        size_t bD = static_cast<size_t>(B) * cfg.d_model;
        size_t bF = static_cast<size_t>(B) * cfg.d_ff;
        x.resize(bD); e_anchor.resize(bD); inj_buf.resize(bD); prev_x.resize(bD); xn.resize(bD);
        q.resize(bD); k.resize(bD); v.resize(bD); alpha.resize(bD);
        attn_out.resize(bD); o_proj.resize(bD); f_gate.resize(bF); f_up.resize(bF);
        scores.resize(static_cast<size_t>(cfg.n_heads) * cfg.window_size);
        qx.resize(static_cast<size_t>(B) * max_pad);
        x_sums.resize(static_cast<size_t>(B));
        x_scales.resize(static_cast<size_t>(B));
    }
};

struct BitLoopModel {
    ModelConfig cfg;
    ThreadPool pool;
    Workspace ws;

    bool is_gen2 = false;
    bool is_gen3 = false;
    bool is_gen5 = false;
    bool has_val_head = false;
    std::vector<float> rank_emb; // [8 * d_model] for Gen-2/Gen-3/Gen-5 (BL16/BL18/BL19/BL20)
    std::vector<float> file_emb; // [8 * d_model] for Gen-2/Gen-3/Gen-5/BL20
    std::vector<float> atk_emb, def_emb, pin_emb, undef_emb; // Gen-5 (BL19/BL20)
    std::vector<float> halt_w; // Gen-5 p_halt [d_model]
    float halt_b = 0.0f;
    std::vector<float> val_w;  // BL20 RL Value Head [d_model]
    float val_b = 0.0f;
    AlignedVec<int8_t> embed_q8;
    std::vector<float> embed_scales;
    std::vector<HybridBlock> prelude, core, coda;
    BitLinear w_inject;
    std::vector<float> final_norm;
    std::vector<BitLinear> mtp_adapters;

    std::vector<LayerState> prelude_states;
    std::vector<std::vector<LayerState>> core_states;
    std::vector<LayerState> coda_states;

    void allocate_states() {
        prelude_states.resize(cfg.prelude_layers);
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) prelude_states[i].init(prelude[i].is_gqa, cfg);
        core_states.resize(cfg.max_loops);
        for (int32_t r = 0; r < cfg.max_loops; ++r) {
            core_states[r].resize(cfg.core_layers);
            for (int32_t i = 0; i < cfg.core_layers; ++i) core_states[r][i].init(core[i].is_gqa, cfg);
        }
        coda_states.resize(cfg.coda_layers);
        for (int32_t i = 0; i < cfg.coda_layers; ++i) coda_states[i].init(coda[i].is_gqa, cfg);
    }

    void reset_states() {
        for (auto& s : prelude_states) s.reset();
        for (auto& ls : core_states) for (auto& s : ls) s.reset();
        for (auto& s : coda_states) s.reset();
    }

    void init_random(const ModelConfig& config) {
        cfg = config;
        pool.init(cfg.num_threads);
        ws.max_batch = 0;
        ws.ensure(cfg, 4);
        uint32_t seed = 42;
        embed_q8.resize(static_cast<size_t>(cfg.vocab_size) * cfg.d_model);
        embed_scales.assign(cfg.vocab_size, 0.01f);
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> edist(-64, 64);
        for (size_t i = 0; i < embed_q8.size(); ++i) embed_q8[i] = static_cast<int8_t>(edist(rng));

        prelude.resize(cfg.prelude_layers);
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) prelude[i].init_random(false, cfg, seed += 100);
        core.resize(cfg.core_layers);
        for (int32_t i = 0; i < cfg.core_layers; ++i) core[i].init_random(cfg.is_gqa_layer(i), cfg, seed += 100);
        coda.resize(cfg.coda_layers);
        for (int32_t i = 0; i < cfg.coda_layers; ++i) coda[i].init_random(false, cfg, seed += 100);

        HybridBlock tmp_inj; tmp_inj.init_random(true, cfg, seed += 100);
        w_inject = std::move(tmp_inj.w_q);
        final_norm.assign(cfg.d_model, 1.0f);

        mtp_adapters.resize(cfg.mtp_heads);
        for (int32_t m = 0; m < cfg.mtp_heads; ++m) {
            HybridBlock tmp; tmp.init_random(true, cfg, seed += 100);
            mtp_adapters[m] = std::move(tmp.w_q);
        }
        allocate_states();
    }

    bool load_bl15(const std::string& path, int32_t threads_override = 0) {
        std::ifstream is(path, std::ios::binary);
        if (!is) return false;
        char magic[4] = {};
        if (!is.read(magic, 4)) return false;
        if (std::memcmp(magic, "BL15", 4) == 0) { is_gen2 = false; is_gen3 = false; is_gen5 = false; has_val_head = false; }
        else if (std::memcmp(magic, "BL16", 4) == 0) { is_gen2 = true; is_gen3 = false; is_gen5 = false; has_val_head = false; }
        else if (std::memcmp(magic, "BL18", 4) == 0) { is_gen2 = true; is_gen3 = true; is_gen5 = false; has_val_head = false; }
        else if (std::memcmp(magic, "BL19", 4) == 0) { is_gen2 = true; is_gen3 = true; is_gen5 = true; has_val_head = false; }
        else if (std::memcmp(magic, "BL20", 4) == 0) { is_gen2 = true; is_gen3 = true; is_gen5 = true; has_val_head = true; }
        else return false;
        if (!is.read(reinterpret_cast<char*>(&cfg), sizeof(ModelConfig))) return false;
        if (cfg.vocab_size <= 0 || cfg.d_model <= 0 || cfg.d_ff <= 0 || cfg.n_heads <= 0 ||
            cfg.max_loops <= 0 || cfg.core_layers <= 0) return false;
        if (threads_override > 0) cfg.num_threads = threads_override;
        else cfg.num_threads = std::min(4, std::max(1, int32_t(std::thread::hardware_concurrency())));

        pool.init(cfg.num_threads);
        ws.max_batch = 0;
        ws.ensure(cfg, is_gen5 ? tok::SEQ_LEN_V5 : (is_gen3 ? tok::SEQ_LEN_V3 : tok::SEQ_LEN));

        size_t emb_n = static_cast<size_t>(cfg.vocab_size) * cfg.d_model;
        embed_q8.resize(emb_n);
        if (!is.read(reinterpret_cast<char*>(embed_q8.ptr()), static_cast<std::streamsize>(emb_n))) return false;
        embed_scales.resize(cfg.vocab_size);
        if (!is.read(reinterpret_cast<char*>(embed_scales.data()),
                     static_cast<std::streamsize>(cfg.vocab_size * sizeof(float)))) return false;
        if (is_gen2) {
            if (!read_f32_vec(is, rank_emb) || !read_f32_vec(is, file_emb)) return false;
            size_t need = static_cast<size_t>(8) * cfg.d_model;
            if (rank_emb.size() != need || file_emb.size() != need) return false;
        } else {
            rank_emb.clear();
            file_emb.clear();
        }
        if (is_gen5) {
            if (!read_f32_vec(is, atk_emb) || !read_f32_vec(is, def_emb) ||
                !read_f32_vec(is, pin_emb) || !read_f32_vec(is, undef_emb)) return false;
            if (atk_emb.size() != static_cast<size_t>(5) * cfg.d_model ||
                def_emb.size() != static_cast<size_t>(5) * cfg.d_model ||
                pin_emb.size() != static_cast<size_t>(2) * cfg.d_model ||
                undef_emb.size() != static_cast<size_t>(2) * cfg.d_model) return false;
        } else {
            atk_emb.clear(); def_emb.clear(); pin_emb.clear(); undef_emb.clear();
        }

        prelude.resize(cfg.prelude_layers);
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) {
            bool ok = is_gen3 ? prelude[i].read_bl18(is, false, cfg) : prelude[i].read_bl15(is, false, cfg);
            if (!ok) return false;
        }
        core.resize(cfg.core_layers);
        for (int32_t i = 0; i < cfg.core_layers; ++i) {
            bool ok = is_gen3 ? core[i].read_bl18(is, cfg.is_gqa_layer(i), cfg) : core[i].read_bl15(is, cfg.is_gqa_layer(i), cfg);
            if (!ok) return false;
        }
        coda.resize(cfg.coda_layers);
        for (int32_t i = 0; i < cfg.coda_layers; ++i) {
            bool ok = is_gen3 ? coda[i].read_bl18(is, false, cfg) : coda[i].read_bl15(is, false, cfg);
            if (!ok) return false;
        }
        if (!(is_gen3 ? w_inject.read_bin_1b(is) : w_inject.read_bin(is))) return false;
        if (!read_f32_vec(is, final_norm)) return false;
        mtp_adapters.resize(cfg.mtp_heads);
        for (int32_t m = 0; m < cfg.mtp_heads; ++m)
            if (!(is_gen3 ? mtp_adapters[m].read_bin_1b(is) : mtp_adapters[m].read_bin(is))) return false;
        if (is_gen5) {
            std::vector<float> hb_vec;
            if (!read_f32_vec(is, halt_w) || !read_f32_vec(is, hb_vec)) return false;
            if (halt_w.size() != static_cast<size_t>(cfg.d_model) || hb_vec.size() != 1) return false;
            halt_b = hb_vec[0];
        } else {
            halt_w.clear();
            halt_b = 0.0f;
        }
        if (has_val_head) {
            std::vector<float> vb_vec;
            if (!read_f32_vec(is, val_w) || !read_f32_vec(is, vb_vec)) return false;
            if (val_w.size() != static_cast<size_t>(cfg.d_model) || vb_vec.size() != 1) return false;
            val_b = vb_vec[0];
        } else {
            val_w.clear();
            val_b = 0.0f;
        }

        allocate_states();
        return true;
    }

    void quantize_batch(const float* src, int32_t B, int32_t in_dim, int32_t in_pad) {
        for (int32_t b = 0; b < B; ++b) {
            ws.x_scales[b] = quantize_absmax_i8(
                src + static_cast<size_t>(b) * in_dim, in_dim, in_pad,
                ws.qx.ptr() + static_cast<size_t>(b) * in_pad, ws.x_sums[b]);
        }
    }

    void run_block_batch(const HybridBlock& blk, LayerState& st,
                         float* x_batch, int32_t B, int32_t start_pos) {
        const int32_t D = cfg.d_model, H = cfg.n_heads, Hd = cfg.head_dim();
        const int32_t d_pad = ws.d_pad, ff_pad = ws.ff_pad;

        for (int32_t b = 0; b < B; ++b) {
            rms_norm(x_batch + b * D, blk.norm_attn.data(), ws.xn.ptr() + b * D, D, cfg.rms_eps);
        }
        quantize_batch(ws.xn.ptr(), B, D, d_pad);
        blk.w_q.forward_quantized(pool, ws.qx.ptr(), d_pad, ws.x_sums.ptr(), ws.x_scales.ptr(), B, ws.q.ptr());
        blk.w_k.forward_quantized(pool, ws.qx.ptr(), d_pad, ws.x_sums.ptr(), ws.x_scales.ptr(), B, ws.k.ptr());
        blk.w_v.forward_quantized(pool, ws.qx.ptr(), d_pad, ws.x_sums.ptr(), ws.x_scales.ptr(), B, ws.v.ptr());

        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(Hd));
        if (!blk.is_gqa) {
            blk.w_gate_alpha.forward_quantized(
                pool, ws.qx.ptr(), d_pad, ws.x_sums.ptr(), ws.x_scales.ptr(), B, ws.alpha.ptr());
            pool.run([&](int tid, int nt) {
                int32_t h0 = (H * tid) / nt, h1 = (H * (tid + 1)) / nt;
                for (int32_t h = h0; h < h1; ++h) {
                    float* S = st.gla_state.data() + static_cast<size_t>(h) * Hd * Hd;
                    for (int32_t b = 0; b < B; ++b) {
                        const float* qh = ws.q.ptr() + b * D + h * Hd;
                        const float* kh = ws.k.ptr() + b * D + h * Hd;
                        const float* vh = ws.v.ptr() + b * D + h * Hd;
                        const float* ah = ws.alpha.ptr() + b * D + h * Hd;
                        float* oh = ws.attn_out.ptr() + b * D + h * Hd;
#if BITLOOP_HAS_AVX2
                        if (Hd == 64) {
                            __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                            __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
                            __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps();
                            __m256 o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
                            const __m256 v0 = _mm256_loadu_ps(vh + 0),  v1 = _mm256_loadu_ps(vh + 8);
                            const __m256 v2 = _mm256_loadu_ps(vh + 16), v3 = _mm256_loadu_ps(vh + 24);
                            const __m256 v4 = _mm256_loadu_ps(vh + 32), v5 = _mm256_loadu_ps(vh + 40);
                            const __m256 v6 = _mm256_loadu_ps(vh + 48), v7 = _mm256_loadu_ps(vh + 56);
                            for (int32_t i = 0; i < 64; ++i) {
                                const __m256 dec = _mm256_set1_ps(sigmoid(ah[i]));
                                const __m256 ki = _mm256_set1_ps(kh[i]);
                                const __m256 qi = _mm256_set1_ps(qh[i]);
                                float* sr = S + i * 64;
                                __m256 s0 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sr + 0),  _mm256_mul_ps(ki, v0));
                                __m256 s1 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sr + 8),  _mm256_mul_ps(ki, v1));
                                __m256 s2 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sr + 16), _mm256_mul_ps(ki, v2));
                                __m256 s3 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sr + 24), _mm256_mul_ps(ki, v3));
                                __m256 s4 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sr + 32), _mm256_mul_ps(ki, v4));
                                __m256 s5 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sr + 40), _mm256_mul_ps(ki, v5));
                                __m256 s6 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sr + 48), _mm256_mul_ps(ki, v6));
                                __m256 s7 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sr + 56), _mm256_mul_ps(ki, v7));
                                _mm256_storeu_ps(sr + 0,  s0); _mm256_storeu_ps(sr + 8,  s1);
                                _mm256_storeu_ps(sr + 16, s2); _mm256_storeu_ps(sr + 24, s3);
                                _mm256_storeu_ps(sr + 32, s4); _mm256_storeu_ps(sr + 40, s5);
                                _mm256_storeu_ps(sr + 48, s6); _mm256_storeu_ps(sr + 56, s7);
                                o0 = _mm256_fmadd_ps(qi, s0, o0); o1 = _mm256_fmadd_ps(qi, s1, o1);
                                o2 = _mm256_fmadd_ps(qi, s2, o2); o3 = _mm256_fmadd_ps(qi, s3, o3);
                                o4 = _mm256_fmadd_ps(qi, s4, o4); o5 = _mm256_fmadd_ps(qi, s5, o5);
                                o6 = _mm256_fmadd_ps(qi, s6, o6); o7 = _mm256_fmadd_ps(qi, s7, o7);
                            }
                            const __m256 sc = _mm256_set1_ps(inv_sqrt_hd);
                            _mm256_storeu_ps(oh + 0,  _mm256_mul_ps(o0, sc)); _mm256_storeu_ps(oh + 8,  _mm256_mul_ps(o1, sc));
                            _mm256_storeu_ps(oh + 16, _mm256_mul_ps(o2, sc)); _mm256_storeu_ps(oh + 24, _mm256_mul_ps(o3, sc));
                            _mm256_storeu_ps(oh + 32, _mm256_mul_ps(o4, sc)); _mm256_storeu_ps(oh + 40, _mm256_mul_ps(o5, sc));
                            _mm256_storeu_ps(oh + 48, _mm256_mul_ps(o6, sc)); _mm256_storeu_ps(oh + 56, _mm256_mul_ps(o7, sc));
                            continue;
                        }
#endif
                        for (int32_t i = 0; i < Hd; ++i) {
                            float dec = sigmoid(ah[i]), ki = kh[i];
                            float* sr = S + i * Hd;
                            for (int32_t j = 0; j < Hd; ++j) sr[j] = dec * sr[j] + ki * vh[j];
                        }
                        for (int32_t j = 0; j < Hd; ++j) {
                            float sum = 0.0f;
                            for (int32_t i = 0; i < Hd; ++i) sum += qh[i] * S[i * Hd + j];
                            oh[j] = sum * inv_sqrt_hd;
                        }
                    }
                }
            });
        } else {
            const int32_t kv_dim = cfg.n_kv_heads * Hd;
            const int32_t kv_mul = H / cfg.n_kv_heads;
            const int32_t bidir_lim = is_gen5 ? tok::BIDIR_PREFIX_V5 : tok::BIDIR_PREFIX;
            const int32_t sq_off = is_gen5 ? tok::BOARD_OFF_V5 : 0;
            const bool do_bidir = is_gen2 && start_pos < bidir_lim && B > 1;
            auto gqa_attend = [&](int32_t b, int32_t pos, int32_t j_end) {
                float* qb = ws.q.ptr() + b * D;
                int32_t ctx_len = std::min(j_end + 1, st.window_size);
                pool.run([&](int tid, int nt) {
                    int32_t h0 = (H * tid) / nt, h1 = (H * (tid + 1)) / nt;
                    for (int32_t h = h0; h < h1; ++h) {
                        int32_t kvh = h / kv_mul;
                        const float* qh = qb + h * Hd;
                        float* scores = ws.scores.ptr() + static_cast<size_t>(h) * st.window_size;
                        float max_s = -1e30f;
                        for (int32_t t = 0; t < ctx_len; ++t) {
                            const float* kt = st.k_cache.data() + static_cast<size_t>(t) * kv_dim + kvh * Hd;
                            float dot = 0.0f;
#if BITLOOP_HAS_AVX2
                            if (Hd == 64) {
                                __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(qh + 0),  _mm256_loadu_ps(kt + 0));
                                __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(qh + 8),  _mm256_loadu_ps(kt + 8));
                                __m256 a2 = _mm256_mul_ps(_mm256_loadu_ps(qh + 16), _mm256_loadu_ps(kt + 16));
                                __m256 a3 = _mm256_mul_ps(_mm256_loadu_ps(qh + 24), _mm256_loadu_ps(kt + 24));
                                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + 32), _mm256_loadu_ps(kt + 32), a0);
                                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + 40), _mm256_loadu_ps(kt + 40), a1);
                                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + 48), _mm256_loadu_ps(kt + 48), a2);
                                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + 56), _mm256_loadu_ps(kt + 56), a3);
                                dot = hsum_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
                            } else
#endif
                            { for (int32_t i = 0; i < Hd; ++i) dot += qh[i] * kt[i]; }
                            float s = dot * inv_sqrt_hd;
                            int32_t sq_p = pos - sq_off, sq_t = t - sq_off;
                            if (!blk.rel_bias.empty() && sq_p >= 0 && sq_p < 64 && sq_t >= 0 && sq_t < 64) {
                                int32_t dr = (sq_p >> 3) - (sq_t >> 3) + 7;
                                int32_t dc = (sq_p & 7) - (sq_t & 7) + 7;
                                s += blk.rel_bias[(h * 15 + dr) * 15 + dc];
                            }
                            scores[t] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_exp = 0.0f;
                        int32_t t = 0;
#if BITLOOP_HAS_AVX2
                        const __m256 vmax = _mm256_set1_ps(max_s);
                        __m256 vsum = _mm256_setzero_ps();
                        for (; t + 8 <= ctx_len; t += 8) {
                            __m256 e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores + t), vmax));
                            _mm256_storeu_ps(scores + t, e);
                            vsum = _mm256_add_ps(vsum, e);
                        }
                        sum_exp = hsum_ps(vsum);
#endif
                        for (; t < ctx_len; ++t) {
                            float e = fast_exp_scalar(scores[t] - max_s);
                            scores[t] = e;
                            sum_exp += e;
                        }
                        float inv_sum = 1.0f / (sum_exp + 1e-9f);
                        float* oh = ws.attn_out.ptr() + b * D + h * Hd;
#if BITLOOP_HAS_AVX2
                        if (Hd == 64) {
                            __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps();
                            __m256 o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
                            __m256 o4 = _mm256_setzero_ps(), o5 = _mm256_setzero_ps();
                            __m256 o6 = _mm256_setzero_ps(), o7 = _mm256_setzero_ps();
                            for (int32_t tt = 0; tt < ctx_len; ++tt) {
                                const __m256 w = _mm256_set1_ps(scores[tt] * inv_sum);
                                const float* vt = st.v_cache.data() + static_cast<size_t>(tt) * kv_dim + kvh * 64;
                                o0 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vt + 0),  o0);
                                o1 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vt + 8),  o1);
                                o2 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vt + 16), o2);
                                o3 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vt + 24), o3);
                                o4 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vt + 32), o4);
                                o5 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vt + 40), o5);
                                o6 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vt + 48), o6);
                                o7 = _mm256_fmadd_ps(w, _mm256_loadu_ps(vt + 56), o7);
                            }
                            _mm256_storeu_ps(oh + 0,  o0); _mm256_storeu_ps(oh + 8,  o1);
                            _mm256_storeu_ps(oh + 16, o2); _mm256_storeu_ps(oh + 24, o3);
                            _mm256_storeu_ps(oh + 32, o4); _mm256_storeu_ps(oh + 40, o5);
                            _mm256_storeu_ps(oh + 48, o6); _mm256_storeu_ps(oh + 56, o7);
                            continue;
                        }
#endif
                        std::fill(oh, oh + Hd, 0.0f);
                        for (int32_t tt = 0; tt < ctx_len; ++tt) {
                            float w = scores[tt] * inv_sum;
                            const float* vt = st.v_cache.data() + static_cast<size_t>(tt) * kv_dim + kvh * Hd;
                            for (int32_t i = 0; i < Hd; ++i) oh[i] += w * vt[i];
                        }
                    }
                });
                (void)pos;
            };
            if (do_bidir) {
                // Gen-2 Prefix-LM: write K/V for entire prefix batch first, then bidirectional attend [0..77].
                for (int32_t b = 0; b < B; ++b) {
                    int32_t pos = start_pos + b;
                    float* qb = ws.q.ptr() + b * D;
                    float* kb = ws.k.ptr() + b * kv_dim;
                    float* vb = ws.v.ptr() + b * kv_dim;
                    apply_rope(qb, H, Hd, pos, cfg.rope_theta);
                    apply_rope(kb, cfg.n_kv_heads, Hd, pos, cfg.rope_theta);
                    int32_t slot = pos % st.window_size;
                    std::memcpy(st.k_cache.data() + static_cast<size_t>(slot) * kv_dim, kb, kv_dim * sizeof(float));
                    std::memcpy(st.v_cache.data() + static_cast<size_t>(slot) * kv_dim, vb, kv_dim * sizeof(float));
                }
                int32_t max_pos = start_pos + B - 1;
                for (int32_t b = 0; b < B; ++b) {
                    int32_t pos = start_pos + b;
                    int32_t j_end = (pos < bidir_lim) ? std::min(max_pos, bidir_lim - 1) : pos;
                    gqa_attend(b, pos, j_end);
                }
            } else {
                for (int32_t b = 0; b < B; ++b) {
                    int32_t pos = start_pos + b;
                    float* qb = ws.q.ptr() + b * D;
                    float* kb = ws.k.ptr() + b * kv_dim;
                    float* vb = ws.v.ptr() + b * kv_dim;
                    apply_rope(qb, H, Hd, pos, cfg.rope_theta);
                    apply_rope(kb, cfg.n_kv_heads, Hd, pos, cfg.rope_theta);
                    int32_t slot = pos % st.window_size;
                    std::memcpy(st.k_cache.data() + static_cast<size_t>(slot) * kv_dim, kb, kv_dim * sizeof(float));
                    std::memcpy(st.v_cache.data() + static_cast<size_t>(slot) * kv_dim, vb, kv_dim * sizeof(float));
                    gqa_attend(b, pos, pos);
                }
            }
        }

        quantize_batch(ws.attn_out.ptr(), B, D, d_pad);
        blk.w_o.forward_quantized(pool, ws.qx.ptr(), d_pad, ws.x_sums.ptr(), ws.x_scales.ptr(), B, ws.o_proj.ptr());
        const size_t bD = static_cast<size_t>(B) * D;
        for (size_t i = 0; i < bD; ++i) x_batch[i] += ws.o_proj[i];

        for (int32_t b = 0; b < B; ++b) {
            rms_norm(x_batch + b * D, blk.norm_ffn.data(), ws.xn.ptr() + b * D, D, cfg.rms_eps);
        }
        quantize_batch(ws.xn.ptr(), B, D, d_pad);
        blk.w_ff_gate.forward_quantized(pool, ws.qx.ptr(), d_pad, ws.x_sums.ptr(), ws.x_scales.ptr(), B, ws.f_gate.ptr());
        blk.w_ff_up.forward_quantized(pool, ws.qx.ptr(), d_pad, ws.x_sums.ptr(), ws.x_scales.ptr(), B, ws.f_up.ptr());
        swiglu_inplace(ws.f_gate.ptr(), ws.f_up.ptr(), static_cast<size_t>(B) * cfg.d_ff);
        quantize_batch(ws.f_gate.ptr(), B, cfg.d_ff, ff_pad);
        blk.w_ff_down.forward_quantized(pool, ws.qx.ptr(), ff_pad, ws.x_sums.ptr(), ws.x_scales.ptr(), B, ws.o_proj.ptr());
        for (size_t i = 0; i < bD; ++i) x_batch[i] += ws.o_proj[i];
    }

    int32_t forward_tokens(const std::vector<int32_t>& token_ids, int32_t start_pos,
                           int32_t target_loops, bool enable_early_exit,
                           std::vector<float>& main_hidden_out,
                           std::vector<std::vector<float>>& mtp_hidden_out,
                           const uint8_t* sq_feat64 = nullptr) {
        const int32_t B = static_cast<int32_t>(token_ids.size());
        const int32_t D = cfg.d_model;
        const size_t bD = static_cast<size_t>(B) * D;
        const int32_t loops = std::max(1, std::min(target_loops, cfg.max_loops));
        const int32_t sq_off = is_gen5 ? tok::BOARD_OFF_V5 : 0;
        ws.ensure(cfg, B);

        for (int32_t b = 0; b < B; ++b) {
            int32_t tid = token_ids[b] % cfg.vocab_size;
            float sc = embed_scales[tid];
            const int8_t* src = embed_q8.ptr() + static_cast<size_t>(tid) * D;
            int32_t abs_pos = start_pos + b;
            if (is_gen2 && abs_pos >= sq_off && abs_pos < sq_off + 64) {
                int32_t sq = abs_pos - sq_off;
                const float* re = rank_emb.data() + static_cast<size_t>(sq >> 3) * D;
                const float* fe = file_emb.data() + static_cast<size_t>(sq & 7) * D;
                if (is_gen5 && sq_feat64) {
                    uint8_t f = sq_feat64[sq];
                    const float* ae = atk_emb.data() + static_cast<size_t>(std::min(4, int(f & 7))) * D;
                    const float* de = def_emb.data() + static_cast<size_t>(std::min(4, int((f >> 3) & 7))) * D;
                    const float* pe = pin_emb.data() + static_cast<size_t>((f >> 6) & 1) * D;
                    const float* ue = undef_emb.data() + static_cast<size_t>((f >> 7) & 1) * D;
                    for (int32_t i = 0; i < D; ++i)
                        ws.x[b * D + i] = static_cast<float>(src[i]) * sc + re[i] + fe[i] + ae[i] + de[i] + pe[i] + ue[i];
                } else {
                    for (int32_t i = 0; i < D; ++i) ws.x[b * D + i] = static_cast<float>(src[i]) * sc + re[i] + fe[i];
                }
            } else {
                for (int32_t i = 0; i < D; ++i) ws.x[b * D + i] = static_cast<float>(src[i]) * sc;
            }
        }
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) {
            run_block_batch(prelude[i], prelude_states[i], ws.x.ptr(), B, start_pos);
        }
        std::memcpy(ws.e_anchor.ptr(), ws.x.ptr(), bD * sizeof(float));
        quantize_batch(ws.e_anchor.ptr(), B, D, ws.d_pad);
        w_inject.forward_quantized(pool, ws.qx.ptr(), ws.d_pad, ws.x_sums.ptr(), ws.x_scales.ptr(), B, ws.inj_buf.ptr());

        int32_t actual_loops = 0;
        const float loop_scale = 1.0f / std::sqrt(static_cast<float>(loops));
        for (int32_t r = 0; r < loops; ++r) {
            if (enable_early_exit) std::memcpy(ws.prev_x.ptr(), ws.x.ptr(), bD * sizeof(float));
            for (size_t i = 0; i < bD; ++i) ws.x[i] += loop_scale * ws.inj_buf[i];
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                run_block_batch(core[i], core_states[r][i], ws.x.ptr(), B, start_pos);
            }
            actual_loops = r + 1;
            if (enable_early_exit && actual_loops >= cfg.min_loops) {
                float diff_sq = 0.0f, norm_sq = 1e-6f;
                for (size_t i = 0; i < bD; ++i) {
                    float d = ws.x[i] - ws.prev_x[i];
                    diff_sq += d * d;
                    norm_sq += ws.x[i] * ws.x[i];
                }
                if (std::sqrt(diff_sq / norm_sq) < cfg.early_exit_eps) break;
            }
        }
        for (int32_t i = 0; i < cfg.coda_layers; ++i) {
            run_block_batch(coda[i], coda_states[i], ws.x.ptr(), B, start_pos);
        }
        main_hidden_out.resize(bD);
        for (int32_t b = 0; b < B; ++b) {
            rms_norm(ws.x.ptr() + b * D, final_norm.data(), main_hidden_out.data() + b * D, D, cfg.rms_eps);
        }
        mtp_hidden_out.resize(cfg.mtp_heads);
        const float* last_h = main_hidden_out.data() + static_cast<size_t>(B - 1) * D;
        quantize_batch(last_h, 1, D, ws.d_pad);
        for (int32_t m = 0; m < cfg.mtp_heads; ++m) {
            mtp_hidden_out[m].resize(D);
            mtp_adapters[m].forward_quantized(
                pool, ws.qx.ptr(), ws.d_pad, ws.x_sums.ptr(), ws.x_scales.ptr(), 1, mtp_hidden_out[m].data());
        }
        return actual_loops;
    }

    // Candidate-masked lm_head scoring (only computes dot products for allowed BL-Lang token IDs).
    void score_candidates(const float* hidden, const std::vector<uint16_t>& cands,
                          std::vector<float>& out_logits) {
        const int32_t D = cfg.d_model;
        ws.ensure(cfg, 1);
        quantize_batch(hidden, 1, D, ws.d_pad);
        const int8_t* qx = ws.qx.ptr();
        const int32_t xsum = ws.x_sums[0];
        const float xscale = ws.x_scales[0];
        out_logits.resize(cands.size());

        for (size_t ci = 0; ci < cands.size(); ++ci) {
            uint16_t v = cands[ci];
            const int8_t* row = embed_q8.ptr() + static_cast<size_t>(v) * D;
            int32_t dot = 0;
#if BITLOOP_HAS_AVXVNNI
            const __m256i sign_flip = _mm256_set1_epi8(static_cast<char>(0x80));
            __m256i acc = _mm256_setzero_si256();
            int32_t d = 0;
            for (; d + 32 <= D; d += 32) {
                __m256i wu = _mm256_xor_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(row + d)), sign_flip);
                __m256i xv = _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + d));
                acc = _mm256_dpbusd_avx_epi32(acc, wu, xv);
            }
            dot = hsum_epi32(acc) - 128 * xsum;
            for (int32_t k = d; k < D; ++k) dot += int32_t(row[k]) * int32_t(qx[k]);
#elif BITLOOP_HAS_AVX2
            (void)xsum;
            __m256i acc = _mm256_setzero_si256();
            int32_t d = 0;
            for (; d + 16 <= D; d += 16) {
                __m256i w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + d)));
                __m256i x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qx + d)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16, x16));
            }
            dot = hsum_epi32(acc);
            for (int32_t k = d; k < D; ++k) dot += int32_t(row[k]) * int32_t(qx[k]);
#else
            (void)xsum;
            for (int32_t d = 0; d < D; ++d) dot += int32_t(row[d]) * int32_t(qx[d]);
#endif
            out_logits[ci] = static_cast<float>(dot) * (embed_scales[v] * xscale);
        }
    }

    template <int B>
    void compute_logits_range(const int8_t* qx, int32_t qx_stride, const int32_t* x_sums,
                              const float* x_scales, float* logits_base, int32_t v0, int32_t v1) const {
        const int32_t D = cfg.d_model, V = cfg.vocab_size;
#if !BITLOOP_HAS_AVXVNNI
        (void)x_sums;
#endif
#if BITLOOP_HAS_AVXVNNI
        const __m256i sign_flip = _mm256_set1_epi8(static_cast<char>(0x80));
        for (int32_t v = v0; v < v1; ++v) {
            const int8_t* row = embed_q8.ptr() + static_cast<size_t>(v) * D;
            __m256i acc[B];
            for (int b = 0; b < B; ++b) acc[b] = _mm256_setzero_si256();
            int32_t d = 0;
            for (; d + 32 <= D; d += 32) {
                const __m256i wu = _mm256_xor_si256(
                    _mm256_load_si256(reinterpret_cast<const __m256i*>(row + d)), sign_flip);
                for (int b = 0; b < B; ++b) {
                    acc[b] = _mm256_dpbusd_avx_epi32(
                        acc[b], wu, _mm256_load_si256(reinterpret_cast<const __m256i*>(qx + static_cast<size_t>(b) * qx_stride + d)));
                }
            }
            float w_s = embed_scales[v];
            for (int b = 0; b < B; ++b) {
                int32_t dot = hsum_epi32(acc[b]) - 128 * x_sums[b];
                for (int32_t k = d; k < D; ++k) dot += int32_t(row[k]) * int32_t(qx[static_cast<size_t>(b) * qx_stride + k]);
                logits_base[static_cast<size_t>(b) * V + v] = static_cast<float>(dot) * (w_s * x_scales[b]);
            }
        }
#elif BITLOOP_HAS_AVX2
        for (int32_t v = v0; v < v1; ++v) {
            const int8_t* row = embed_q8.ptr() + static_cast<size_t>(v) * D;
            __m256i acc[B];
            for (int b = 0; b < B; ++b) acc[b] = _mm256_setzero_si256();
            int32_t d = 0;
            for (; d + 16 <= D; d += 16) {
                const __m256i w16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + d)));
                for (int b = 0; b < B; ++b) {
                    const __m256i x16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        reinterpret_cast<const __m128i*>(qx + static_cast<size_t>(b) * qx_stride + d)));
                    acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(w16, x16));
                }
            }
            float w_s = embed_scales[v];
            for (int b = 0; b < B; ++b) {
                int32_t dot = hsum_epi32(acc[b]);
                for (int32_t k = d; k < D; ++k) dot += int32_t(row[k]) * int32_t(qx[static_cast<size_t>(b) * qx_stride + k]);
                logits_base[static_cast<size_t>(b) * V + v] = static_cast<float>(dot) * (w_s * x_scales[b]);
            }
        }
#else
        for (int32_t v = v0; v < v1; ++v) {
            const int8_t* row = embed_q8.ptr() + static_cast<size_t>(v) * D;
            float w_s = embed_scales[v];
            for (int b = 0; b < B; ++b) {
                int32_t dot = 0;
                const int8_t* xp = qx + static_cast<size_t>(b) * qx_stride;
                for (int32_t d = 0; d < D; ++d) dot += int32_t(row[d]) * int32_t(xp[d]);
                logits_base[static_cast<size_t>(b) * V + v] = static_cast<float>(dot) * (w_s * x_scales[b]);
            }
        }
#endif
    }

    void compute_logits(const float* hidden_batch, int32_t B, float* logits_out) {
        ws.ensure(cfg, B);
        quantize_batch(hidden_batch, B, cfg.d_model, ws.d_pad);
        const int32_t V = cfg.vocab_size;
        for (int32_t b0 = 0; b0 < B; b0 += 4) {
            int32_t cur = std::min(4, B - b0);
            const int8_t* qptr = ws.qx.ptr() + static_cast<size_t>(b0) * ws.d_pad;
            const int32_t* sptr = ws.x_sums.ptr() + b0;
            const float* scptr = ws.x_scales.ptr() + b0;
            float* lptr = logits_out + static_cast<size_t>(b0) * V;
            pool.run([&](int tid, int nt) {
                int32_t v0 = (V * tid) / nt, v1 = (V * (tid + 1)) / nt;
                if (v0 >= v1) return;
                if (cur == 1)      compute_logits_range<1>(qptr, ws.d_pad, sptr, scptr, lptr, v0, v1);
                else if (cur == 2) compute_logits_range<2>(qptr, ws.d_pad, sptr, scptr, lptr, v0, v1);
                else if (cur == 3) compute_logits_range<3>(qptr, ws.d_pad, sptr, scptr, lptr, v0, v1);
                else               compute_logits_range<4>(qptr, ws.d_pad, sptr, scptr, lptr, v0, v1);
            });
        }
    }

    float eval_p_halt(const float* h) const {
        if (halt_w.empty()) return 1.0f;
        float z = halt_b;
        for (int32_t i = 0; i < cfg.d_model; ++i) z += halt_w[i] * h[i];
        return sigmoid(z);
    }

    float eval_val_head(const float* h) const {
        if (!has_val_head || val_w.empty()) return 0.0f;
        float z = val_b;
        for (int32_t i = 0; i < cfg.d_model; ++i) z += val_w[i] * h[i];
        return std::tanh(z);
    }

    struct PrefixSnap {
        std::vector<LayerState> pre, coda;
        std::vector<std::vector<LayerState>> core;
        int32_t len = 0;
    };
    PrefixSnap snapshot_prefix(int32_t len, int32_t loops) const {
        PrefixSnap s;
        s.len = len;
        s.pre = prelude_states;
        s.coda = coda_states;
        s.core.resize(loops);
        for (int32_t r = 0; r < loops; ++r) s.core[r] = core_states[r];
        return s;
    }
    void restore_prefix(const PrefixSnap& s) {
        for (size_t i = 0; i < s.pre.size() && i < prelude_states.size(); ++i)
            prelude_states[i].copy_prefix_from(s.pre[i], s.len);
        for (size_t r = 0; r < s.core.size() && r < core_states.size(); ++r)
            for (size_t i = 0; i < s.core[r].size() && i < core_states[r].size(); ++i)
                core_states[r][i].copy_prefix_from(s.core[r][i], s.len);
        for (size_t i = 0; i < s.coda.size() && i < coda_states.size(); ++i)
            coda_states[i].copy_prefix_from(s.coda[i], s.len);
    }

    void print_memory_report() const {
        size_t pre_b = 0, core_b = 0, coda_b = 0, st_b = 0, mtp_b = 0;
        for (const auto& b : prelude) pre_b += b.weight_bytes();
        for (const auto& b : core) core_b += b.weight_bytes();
        for (const auto& b : coda) coda_b += b.weight_bytes();
        for (const auto& s : prelude_states) st_b += s.state_bytes();
        for (const auto& ls : core_states) for (const auto& s : ls) st_b += s.state_bytes();
        for (const auto& s : coda_states) st_b += s.state_bytes();
        for (const auto& m : mtp_adapters) mtp_b += m.memory_bytes();
        size_t inj_b = w_inject.memory_bytes(), emb_b = embed_q8.bytes();
        auto mb = [](size_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); };
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "=== Memory Footprint (" << (is_gen3 ? "1-bit Packed" : "I2 2-bit Packed") << " + INT8 Tied Embed) ===\n";
        std::cout << "  Prelude (" << cfg.prelude_layers << "L):          " << mb(pre_b) << " MB\n";
        std::cout << "  Looped Core (" << cfg.core_layers << "L):      " << mb(core_b) << " MB\n";
        std::cout << "  Input Inject (1x):     " << mb(inj_b) << " MB\n";
        std::cout << "  Coda (" << cfg.coda_layers << "L):             " << mb(coda_b) << " MB\n";
        std::cout << "  MTP Adapters (" << cfg.mtp_heads << "H):     " << mb(mtp_b) << " MB\n";
        std::cout << "  Embeddings (Q8):       " << mb(emb_b) << " MB\n";
        std::cout << "  Runtime State + KV:    " << mb(st_b) << " MB  (" << cfg.max_loops << "x core depth states)\n";
        std::cout << "  TOTAL Active RAM:      " << mb(pre_b + core_b + inj_b + coda_b + mtp_b + emb_b + st_b) << " MB\n\n";
    }
};

// ============================================================================
// Chess Inference (Adaptive <T_BIN> -> <Rx>, Candidate-Masked Legal Moves, MTP PV)
// ============================================================================
struct MoveProb {
    Move move;
    uint16_t tok_id = 0;
    float prob = 0.0f;
};

struct SearchResult {
    uint16_t t_tok = tok::T_FAST;
    uint16_t r_tok = tok::R2;
    int32_t loops_used = 2;
    uint16_t tag_tok = tok::TAG_QUIET;
    uint16_t pos_eval_tok = tok::POS_BASE + 5;
    uint16_t tac_type_tok = tok::TAC_NONE;
    uint16_t threat_tok = tok::THREAT_NONE;
    uint16_t trade_tok = tok::TRD_QUIET;
    uint16_t c1_tok = tok::UNK;
    uint16_t c2_tok = tok::UNK;
    uint16_t eval_tok = tok::EV_BASE + 5;
    int32_t nodes_used = 1;
    std::string thinking_str;
    std::vector<MoveProb> ranked_moves; // Sorted descending, probs sum to 1.0 over legal moves
    std::vector<std::string> pv;        // Final legal PV starting at bestmove
    double elapsed_ms = 0.0;
};

static constexpr float kTpuct = 2.0f;
static int g_leaf_mode = -1; // -1=auto (BL20->full, BL19->qpos, else legacy), 0=legacy, 1=q, 2=qpos, 3=full

static int parse_leaf_mode(const std::string& s) {
    if (s == "legacy") return 0;
    if (s == "q") return 1;
    if (s == "qpos") return 2;
    if (s == "full") return 3;
    return -1;
}
static const char* leaf_mode_name(int m, bool has_vh, bool is_g5 = false) {
    if (m < 0) return has_vh ? "full" : (is_g5 ? "qpos" : "legacy");
    static constexpr const char* kN[4] = {"legacy", "q", "qpos", "full"};
    return kN[std::max(0, std::min(3, m))];
}

static std::vector<float> softmax_vec(const std::vector<float>& logits, float temp = 1.0f) {
    float mx = -1e30f;
    for (float v : logits) if (v > mx) mx = v;
    const float inv_t = 1.0f / std::max(1e-3f, temp);
    std::vector<float> p(logits.size());
    double sum = 0.0;
    for (size_t i = 0; i < logits.size(); ++i) {
        p[i] = fast_exp_scalar((logits[i] - mx) * inv_t);
        sum += p[i];
    }
    float inv = static_cast<float>(1.0 / (sum + 1e-12));
    for (auto& v : p) v *= inv;
    return p;
}

static uint64_t board_hash(const ChessBoard& b) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < 64; ++i) { h ^= b.sq[i]; h *= 1099511628211ULL; }
    h ^= uint64_t(b.white_to_move ? 1 : 0); h *= 1099511628211ULL;
    h ^= uint64_t(b.castling); h *= 1099511628211ULL;
    h ^= uint64_t(static_cast<uint8_t>(b.ep_sq + 1)); h *= 1099511628211ULL;
    return h;
}

static inline int32_t t_tok_node_budget(uint16_t t_tok) {
    static constexpr int32_t kBudget[5] = {1, 12, 28, 64, 120};
    int idx = std::max(0, std::min(4, int(t_tok) - int(tok::T_BASE)));
    return kBudget[idx];
}

static bool is_insufficient_material(const ChessBoard& b) {
    int wn = 0, wb = 0, bn = 0, bb = 0, wbc = -1, bbc = -1;
    for (int sq = 0; sq < 64; ++sq) {
        uint8_t p = b.sq[sq];
        if (!p) continue;
        uint8_t pt = ChessBoard::ptype(p);
        if (pt == 1 || pt == 4 || pt == 5) return false;
        if (p == P_WN) ++wn;
        else if (p == P_BN) ++bn;
        else if (p == P_WB) { ++wb; wbc = ((sq >> 3) + (sq & 7)) & 1; }
        else if (p == P_BB) { ++bb; bbc = ((sq >> 3) + (sq & 7)) & 1; }
    }
    int wm = wn + wb, bm = bn + bb;
    if (wm == 0 && bm == 0) return true;
    if ((wm == 1 && bm == 0) || (wm == 0 && bm == 1)) return true;
    return wm == 1 && bm == 1 && wb == 1 && bb == 1 && wbc == bbc;
}

static float opp_king_edge_dist(const ChessBoard& b) {
    uint8_t opp_k = b.white_to_move ? P_BK : P_WK;
    for (int sq = 0; sq < 64; ++sq) {
        if (b.sq[sq] == opp_k) {
            int r = sq >> 3, c = sq & 7;
            int d_edge = std::min(std::min(r, 7 - r), std::min(c, 7 - c));
            return static_cast<float>(3 - d_edge) / 3.0f; // 0=center, 1=edge
        }
    }
    return 0.0f;
}

static inline int mvv_lva_score(const ChessBoard& b, const Move& m) {
    return b.mvv_lva_score(m);
}

static inline float qsearch_material(ChessBoard& b, int depth, float alpha, float beta) {
    return ChessBoard::qsearch_material(b, depth, alpha, beta);
}

static std::vector<MoveProb> select_puct_candidates(const ChessBoard& board,
                                                    const std::vector<MoveProb>& all_ranked,
                                                    int top_k) {
    std::vector<MoveProb> out;
    out.reserve(static_cast<size_t>(top_k + 6));
    std::vector<uint8_t> used(all_ranked.size(), 0);
    size_t nk = std::min<size_t>(static_cast<size_t>(top_k), all_ranked.size());
    for (size_t i = 0; i < nk; ++i) { out.push_back(all_ranked[i]); used[i] = 1; }

    // Inject up to 4 top MVV-LVA captures/promotions not already in Top-K
    std::vector<std::pair<int, size_t>> caps;
    for (size_t i = nk; i < all_ranked.size(); ++i) {
        const Move& m = all_ranked[i].move;
        if ((m.flags & 3) != 0 || m.promo != 0) caps.push_back({mvv_lva_score(board, m), i});
    }
    std::sort(caps.begin(), caps.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t c = 0; c < std::min<size_t>(4, caps.size()); ++c) {
        size_t idx = caps[c].second;
        MoveProb mp = all_ranked[idx];
        mp.prob = std::max(mp.prob, 0.08f);
        out.push_back(mp);
        used[idx] = 1;
    }

    // Inject up to 2 checking moves not yet added
    int chk_added = 0;
    for (size_t i = nk; i < all_ranked.size() && chk_added < 2; ++i) {
        if (used[i]) continue;
        ChessBoard nb = board;
        nb.make_move(all_ranked[i].move);
        if (nb.in_check(nb.white_to_move)) {
            MoveProb mp = all_ranked[i];
            mp.prob = std::max(mp.prob, 0.08f);
            out.push_back(mp);
            used[i] = 1;
            ++chk_added;
        }
    }

    float psum = 0.0f;
    for (const auto& mp : out) psum += mp.prob;
    if (psum > 0.0f) for (auto& mp : out) mp.prob /= psum;
    return out;
}

static int32_t compute_complexity_budget(const std::vector<float>& t_probs,
                                         const std::vector<MoveProb>& ranked_moves,
                                         bool in_check, int mat_diff_stm) {
    const size_t n_legal = ranked_moves.size();
    if (n_legal <= 1) return 1;
    if (ranked_moves[0].prob >= 0.92f && !in_check && mat_diff_stm < 3) return 1;

    float e_tbin = 0.0f;
    for (size_t i = 0; i < t_probs.size() && i < 5; ++i) {
        e_tbin += static_cast<float>(i) * t_probs[i];
    }
    float ent = 0.0f;
    for (const auto& mp : ranked_moves) {
        if (mp.prob > 1e-12f) ent -= mp.prob * std::log(mp.prob);
    }
    float h_norm = std::max(0.0f, std::min(1.0f, ent / std::log(static_cast<float>(n_legal))));

    bool tactical = in_check;
    for (size_t i = 0; i < std::min<size_t>(3, n_legal); ++i) {
        if ((ranked_moves[i].move.flags & 3) != 0 || ranked_moves[i].move.promo != 0) {
            tactical = true;
            break;
        }
    }
    float tac_bonus = tactical ? 0.15f : 0.0f;
    float complexity = (e_tbin < 0.05f)
        ? (h_norm + tac_bonus)
        : (0.45f * (e_tbin / 4.0f) + 0.55f * h_norm + tac_bonus);
    if (complexity < 0.35f) return 12;
    if (complexity < 0.50f) return 28;
    if (complexity < 0.62f) return 64;
    return 120;
}

static int manhattan_king_dist(const ChessBoard& b) {
    int wk = -1, bk = -1;
    for (int sq = 0; sq < 64; ++sq) {
        if (b.sq[sq] == P_WK) wk = sq;
        else if (b.sq[sq] == P_BK) bk = sq;
    }
    if (wk < 0 || bk < 0) return 7;
    return std::abs((wk >> 3) - (bk >> 3)) + std::abs((wk & 7) - (bk & 7));
}

static bool find_mate_in_1(const ChessBoard& board, const std::vector<Move>& legal, Move& out) {
    for (const auto& m : legal) {
        ChessBoard next = board;
        next.make_move(m);
        if (next.in_check(next.white_to_move) && next.generate_legal().empty()) {
            out = m;
            return true;
        }
    }
    return false;
}

static bool find_mate_in_2(const ChessBoard& board, const std::vector<Move>& legal, Move& out) {
    Move dummy;
    for (const auto& m1 : legal) {
        ChessBoard b1 = board;
        b1.make_move(m1);
        if (!b1.in_check(b1.white_to_move)) continue; // Ply-1 checks only (<1 ms)
        auto opp = b1.generate_legal();
        if (opp.empty()) { out = m1; return true; }
        bool all_mate = true;
        for (const auto& m2 : opp) {
            ChessBoard b2 = b1;
            b2.make_move(m2);
            auto l3 = b2.generate_legal();
            if (!find_mate_in_1(b2, l3, dummy)) {
                all_mate = false;
                break;
            }
        }
        if (all_mate) { out = m1; return true; }
    }
    return false;
}

static float eval_expect_from_logits(const std::vector<float>& ev_logits) {
    auto p = softmax_vec(ev_logits);
    float ev = 0.0f;
    for (size_t i = 0; i < p.size() && i < 11; ++i) {
        ev += p[i] * (static_cast<float>(int(i) - 5) / 5.0f);
    }
    return ev;
}

struct MctsNode {
    ChessBoard board;
    std::array<uint16_t, 4> last4{};
    Move move_from_parent{};
    uint16_t tok_from_parent = 0;
    int parent = -1;
    int first_child = -1;
    int n_children = 0;
    int n_legal = 0;
    int ply = 0;
    float prior = 0.0f;
    int visits = 0;
    int val_cnt = 0;
    float value_sum = 0.0f; // Non-mate backups from parent's perspective in [-0.80, 0.80]
    float mate_score = 0.0f; // 0=none, >=50 winning mate for parent, <=-50 losing mate for parent
    bool expanded = false;
    bool terminal = false;
    float terminal_val = 0.0f; // From this node's side-to-move perspective
    uint64_t pos_hash = 0;
};

struct NodeEval {
    bool terminal = false;
    int n_legal = 0;
    float value = 0.0f; // Non-terminal in [-0.80, 0.80], mate = -(100 - ply), draw = 0.0
    std::vector<MoveProb> top_moves;
};

struct ZobristTT {
    struct Entry {
        uint64_t key = 0;
        uint16_t top_tok[6] = {};
        uint8_t  top_p[6] = {};
        uint8_t  n_top = 0;
        uint8_t  depth = 0;
        uint16_t best_tok = 0;
        uint32_t visits = 0;
        float    value = 0.0f;
    };
    std::vector<Entry> table;
    size_t mask = 0;
    uint64_t hits = 0, stores = 0;

    explicit ZobristTT(size_t mb = 128) { resize_mb(mb); }
    void resize_mb(size_t mb) {
        size_t bytes = std::max<size_t>(1, mb) * 1024ULL * 1024ULL;
        size_t cap = 1024;
        while ((cap << 1) * sizeof(Entry) <= bytes) cap <<= 1;
        table.assign(cap, Entry{});
        mask = cap - 1;
        hits = 0; stores = 0;
    }
    void clear() {
        std::fill(table.begin(), table.end(), Entry{});
        hits = 0; stores = 0;
    }
    const Entry* probe(uint64_t key) {
        if (table.empty()) return nullptr;
        const Entry& e = table[key & mask];
        if (e.key == key) { ++hits; return &e; }
        return nullptr;
    }
    void store(uint64_t key, uint16_t best_tok, float value, uint32_t visits, uint8_t depth,
               const std::vector<MoveProb>& tops) {
        if (table.empty()) return;
        Entry& e = table[key & mask];
        if (e.key == key && e.depth > depth && e.visits > visits) return;
        e.key = key;
        e.best_tok = best_tok;
        e.value = value;
        e.visits = visits;
        e.depth = depth;
        e.n_top = static_cast<uint8_t>(std::min<size_t>(6, tops.size()));
        for (uint8_t i = 0; i < e.n_top; ++i) {
            e.top_tok[i] = tops[i].tok_id;
            e.top_p[i] = static_cast<uint8_t>(std::max(0, std::min(255, int(std::lround(tops[i].prob * 255.0f)))));
        }
        ++stores;
    }
};

struct RefuteResult {
    uint16_t r_worst_tok = tok::EOS;
    uint16_t c_tok = tok::SYM_C0;
    float q_after = 0.0f;
};

static RefuteResult analyze_refutation(const ChessBoard& board, const Move& mv,
                                       float q_best, const std::vector<uint64_t>& pos_history) {
    RefuteResult rr;
    const float mat_before = static_cast<float>(board.material_diff_stm());
    ChessBoard nb = board;
    nb.make_move(mv);
    uint64_t nh = nb.zobrist_hash();
    bool is_rep = std::find(pos_history.begin(), pos_history.end(), nh) != pos_history.end();
    auto opp = nb.generate_legal();
    if (opp.empty()) {
        rr.q_after = nb.in_check(nb.white_to_move) ? 100.0f : 0.0f;
        rr.r_worst_tok = tok::EOS;
        rr.c_tok = (is_rep && mat_before >= 1.0f) ? tok::SYM_C3 : tok::SYM_C0;
        return rr;
    }
    struct OppC { int pre; Move m; };
    std::vector<OppC> oc;
    oc.reserve(opp.size());
    for (const auto& om : opp) {
        if (om.promo != 0 && om.promo != 5) continue;
        int sc = ((om.flags & 3) || om.promo) ? (1000 + nb.mvv_lva_score(om)) : nb.static_eval_move_1ply(om);
        oc.push_back({sc, om});
    }
    if (oc.empty()) oc.push_back({0, opp[0]});
    std::sort(oc.begin(), oc.end(), [](const OppC& a, const OppC& b) { return a.pre > b.pre; });
    size_t k = std::min<size_t>(6, oc.size());
    float best_opp_q = -1e9f;
    Move worst_r = oc[0].m;
    for (size_t i = 0; i < k; ++i) {
        ChessBoard b2 = nb;
        b2.make_move(oc[i].m);
        float rq = -qsearch_material(b2, 2, -1e9f, 1e9f);
        if (rq > best_opp_q) { best_opp_q = rq; worst_r = oc[i].m; }
    }
    rr.r_worst_tok = tok::move_vocab().encode(worst_r.to_uci());
    if (rr.r_worst_tok == tok::UNK) rr.r_worst_tok = tok::EOS;
    rr.q_after = -best_opp_q;
    if (is_rep && mat_before >= 1.0f) rr.c_tok = tok::SYM_C3;
    else if ((rr.q_after - mat_before) <= -2.0f || (q_best - rr.q_after) >= 2.0f) rr.c_tok = tok::SYM_C1;
    else {
        auto th = nb.detect_tactical_threat();
        if (th.threat_type_tok == tok::TAC_FORK || th.threat_type_tok == tok::TAC_SKEWER || (rr.q_after - mat_before) <= -1.0f)
            rr.c_tok = tok::SYM_C2;
        else
            rr.c_tok = tok::SYM_C0;
    }
    return rr;
}

using InfoCb = std::function<void(const std::string&)>;

static NodeEval evaluate_node_fast(BitLoopModel& model, const ChessBoard& board,
                                   const std::array<uint16_t, 4>& last4,
                                   int elo, double clk_sec, double base_sec, int top_k, int ply,
                                   ZobristTT* tt = nullptr,
                                   const std::array<uint16_t, tok::LAST12_LEN_V5>* last12 = nullptr,
                                   int rep_cnt = 0) {
    NodeEval ne;
    auto legal = board.generate_legal();
    ne.n_legal = static_cast<int>(legal.size());
    if (legal.empty()) {
        ne.terminal = true;
        ne.value = board.in_check(board.white_to_move) ? -(100.0f - static_cast<float>(ply)) : 0.0f;
        return ne;
    }
    if (board.halfmove >= 100 || is_insufficient_material(board)) {
        ne.terminal = true;
        ne.value = 0.0f;
        return ne;
    }

    uint64_t zk = board.zobrist_hash();
    if (tt) {
        if (const auto* e = tt->probe(zk)) {
            if (e->n_top > 0) {
                std::vector<MoveProb> cached;
                for (uint8_t i = 0; i < e->n_top; ++i) {
                    for (const auto& lm : legal) {
                        uint16_t id = tok::move_vocab().encode(lm.to_uci());
                        if (id == e->top_tok[i]) {
                            cached.push_back({lm, id, std::max(0.01f, float(e->top_p[i]) / 255.0f)});
                            break;
                        }
                    }
                }
                if (!cached.empty()) {
                    float ps = 0.0f;
                    for (auto& mp : cached) ps += mp.prob;
                    for (auto& mp : cached) mp.prob /= ps;
                    ne.value = e->value;
                    ne.top_moves = std::move(cached);
                    return ne;
                }
            }
        }
    }

    std::vector<float> main_h;
    std::vector<std::vector<float>> mtp_h;
    const float* h = nullptr;
    float ev_exp = 0.0f;
    if (model.is_gen5) {
        uint16_t in95[tok::IN_LEN_V5];
        uint8_t feat64[64];
        std::array<uint16_t, tok::LAST12_LEN_V5> l12;
        if (last12) l12 = *last12;
        else { l12.fill(tok::PAD); for (int i = 0; i < 4; ++i) l12[8 + i] = last4[i]; }
        board.encode_input_v5(tok::elo_to_tok(elo), tok::clk_to_tok(clk_sec, base_sec), rep_cnt, l12, in95, feat64);
        std::vector<int32_t> prompt(in95, in95 + tok::IN_LEN_V5);
        prompt.push_back(tok::SYM_D);
        int32_t prefill_loops = std::min(tok::R_PREFILL_V5, model.cfg.max_loops);
        model.reset_states();
        model.forward_tokens(prompt, 0, prefill_loops, false, main_h, mtp_h, feat64);
        h = main_h.data() + static_cast<size_t>(tok::IN_LEN_V5) * model.cfg.d_model;
    } else {
        uint16_t in78[tok::IN_LEN];
        board.encode_input(tok::elo_to_tok(elo), tok::clk_to_tok(clk_sec, base_sec), last4, in78);
        std::vector<int32_t> prompt(in78, in78 + tok::IN_LEN);
        int32_t prefill_loops = std::min(tok::R_PREFILL, model.cfg.max_loops);
        model.reset_states();
        model.forward_tokens(prompt, 0, prefill_loops, false, main_h, mtp_h);
        h = main_h.data() + static_cast<size_t>(tok::IN_LEN - 1) * model.cfg.d_model;
        static const std::vector<uint16_t> ev_cands = {
            tok::EV_BASE + 0, tok::EV_BASE + 1, tok::EV_BASE + 2, tok::EV_BASE + 3,
            tok::EV_BASE + 4, tok::EV_BASE + 5, tok::EV_BASE + 6, tok::EV_BASE + 7,
            tok::EV_BASE + 8, tok::EV_BASE + 9, tok::EV_BASE + 10
        };
        std::vector<float> ev_logits;
        model.score_candidates(h, ev_cands, ev_logits);
        ev_exp = eval_expect_from_logits(ev_logits);
    }

    ChessBoard qb = board;
    float q_mat = qsearch_material(qb, 4, -1e9f, 1e9f);
    float mat_val = std::tanh(q_mat / 6.0f);
    int eff_mode = (g_leaf_mode >= 0) ? g_leaf_mode : (model.has_val_head ? 3 : (model.is_gen5 ? 2 : 0));
    float vh = (model.is_gen5 && eff_mode == 3 && model.has_val_head) ? model.eval_val_head(h) : 0.0f;
    float val = model.is_gen5
        ? eval_leaf_v5_mode(board, q_mat, vh, model.has_val_head, eff_mode)
        : (0.85f * (0.40f * ev_exp + 0.60f * mat_val));
    if (q_mat >= 3.0f) val += 0.04f * opp_king_edge_dist(board);
    if (q_mat >= 5.0f) val += 0.03f * static_cast<float>(14 - manhattan_king_dist(board)) / 14.0f;
    ne.value = std::max(-0.90f, std::min(0.90f, val));

    std::vector<uint16_t> mv_cands;
    mv_cands.reserve(legal.size());
    for (const auto& m : legal) mv_cands.push_back(tok::move_vocab().encode(m.to_uci()));
    std::vector<float> mv_logits;
    model.score_candidates(h, mv_cands, mv_logits);
    auto probs = softmax_vec(mv_logits, kTpuct);
    std::vector<MoveProb> all_ranked;
    all_ranked.reserve(legal.size());
    for (size_t i = 0; i < legal.size(); ++i) all_ranked.push_back({legal[i], mv_cands[i], probs[i]});
    std::sort(all_ranked.begin(), all_ranked.end(),
              [](const MoveProb& a, const MoveProb& b) { return a.prob > b.prob; });
    ne.top_moves = select_puct_candidates(board, all_ranked, top_k);
    if (tt && !ne.top_moves.empty()) {
        tt->store(zk, ne.top_moves[0].tok_id, ne.value, 1, static_cast<uint8_t>(std::max(1, 4 - ply)), ne.top_moves);
    }
    return ne;
}

static void run_puct_search(BitLoopModel& model, const ChessBoard& root_board,
                            const std::array<uint16_t, 4>& root_last4,
                            int elo, double clk_sec, double base_sec,
                            int32_t budget, float root_ev_exp,
                            const std::vector<uint64_t>& pos_history,
                            const std::vector<MoveProb>& root_priors, SearchResult& res,
                            ZobristTT* tt = nullptr,
                            const std::atomic<bool>* stop_flag = nullptr,
                            int64_t max_ms = 0,
                            const InfoCb& info_cb = nullptr) {
    constexpr float kCpuct = 1.25f;
    constexpr int kRootK = 6, kChildK = 4;

    std::vector<MctsNode> nodes;
    nodes.reserve(static_cast<size_t>(budget * 4 + 16));
    MctsNode root;
    root.board = root_board;
    root.last4 = root_last4;
    root.pos_hash = board_hash(root_board);
    root.n_legal = static_cast<int>(res.ranked_moves.size());
    root.ply = 0;
    root.expanded = true;
    root.visits = 1;
    nodes.push_back(root);

    auto is_draw_repeat = [&](uint64_t h, int ancestor) {
        for (int a = ancestor; a >= 0; a = nodes[a].parent) {
            if (nodes[a].pos_hash == h) return true; // Cycle inside search path
        }
        int cnt = static_cast<int>(std::count(pos_history.begin(), pos_history.end(), h));
        for (int a = ancestor; a > 0; a = nodes[a].parent) {
            if (nodes[a].pos_hash == h) ++cnt;
        }
        return cnt >= 2; // 3-fold repetition
    };

    const float rep_val_root = (root_board.material_diff_stm() >= 0) ? -0.15f : 0.0f;

    auto expand_from_top = [&](int u_idx, const std::vector<MoveProb>& top_moves) {
        nodes[u_idx].first_child = static_cast<int>(nodes.size());
        nodes[u_idx].n_children = static_cast<int>(top_moves.size());
        nodes[u_idx].expanded = true;
        int child_ply = nodes[u_idx].ply + 1;
        for (const auto& mp : top_moves) {
            MctsNode ch;
            ch.board = nodes[u_idx].board;
            ch.board.make_move(mp.move);
            ch.pos_hash = board_hash(ch.board);
            ch.ply = child_ply;
            if (is_draw_repeat(ch.pos_hash, u_idx)) {
                ch.terminal = true;
                ch.terminal_val = (child_ply % 2 == 0) ? rep_val_root : -rep_val_root;
            }
            ch.last4 = {nodes[u_idx].last4[1], nodes[u_idx].last4[2], nodes[u_idx].last4[3], mp.tok_id};
            ch.move_from_parent = mp.move;
            ch.tok_from_parent = mp.tok_id;
            ch.parent = u_idx;
            ch.prior = mp.prob;
            nodes.push_back(ch);
        }
    };

    // Seed root children from calibrated T_puct policy + MVV-LVA captures & checks
    std::vector<MoveProb> root_top = select_puct_candidates(root_board, root_priors, kRootK);
    expand_from_top(0, root_top);
    (void)root_ev_exp;

    auto child_q = [&](int c) -> float {
        if (nodes[c].mate_score != 0.0f) return nodes[c].mate_score;
        return (nodes[c].val_cnt > 0) ? (nodes[c].value_sum / static_cast<float>(nodes[c].val_cnt)) : 0.0f;
    };

    auto t_start = std::chrono::steady_clock::now();
    int32_t sims = 0;
    for (int32_t s = 0; s < budget; ++s) {
        if (stop_flag && stop_flag->load(std::memory_order_relaxed)) break;
        if (max_ms > 0 && s > 0) {
            int64_t el = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_start).count();
            if (el >= max_ms) break;
        }
        int cur = 0;
        while (nodes[cur].expanded && !nodes[cur].terminal && nodes[cur].n_children > 0) {
            int fc = nodes[cur].first_child, nc = nodes[cur].n_children;
            int best_c = -1;
            // Ensure every root candidate (incl. injected MVV-LVA captures/checks) is probed once
            if (cur == 0) {
                for (int c = fc; c < fc + nc; ++c) {
                    if (nodes[c].visits == 0 && (best_c < 0 || nodes[c].prior > nodes[best_c].prior)) {
                        best_c = c;
                    }
                }
            }
            if (best_c < 0) {
                float sqrt_p = std::sqrt(static_cast<float>(std::max(1, nodes[cur].visits)));
                best_c = fc;
                float best_sc = -1e30f;
                for (int c = fc; c < fc + nc; ++c) {
                    float q = child_q(c);
                    float u = kCpuct * nodes[c].prior * (sqrt_p / static_cast<float>(1 + nodes[c].visits));
                    if (q + u > best_sc) { best_sc = q + u; best_c = c; }
                }
            }
            cur = best_c;
        }

        float leaf_val = 0.0f;
        if (nodes[cur].terminal) {
            leaf_val = nodes[cur].terminal_val;
        } else {
            NodeEval ne = evaluate_node_fast(model, nodes[cur].board, nodes[cur].last4,
                                             elo, clk_sec, base_sec, kChildK, nodes[cur].ply, tt);
            leaf_val = ne.value;
            nodes[cur].n_legal = ne.n_legal;
            if (ne.terminal) {
                nodes[cur].terminal = true;
                nodes[cur].terminal_val = ne.value;
            } else if (!ne.top_moves.empty()) {
                expand_from_top(cur, ne.top_moves);
            }
        }
        ++sims;

        // Backpropagate: minimax on proven mate branches (|v|>=50), mean on normal evals ([-0.80,0.80])
        float v = leaf_val;
        bool prop_mate = (std::fabs(v) >= 50.0f);
        int b = cur;
        while (b >= 0) {
            nodes[b].visits += 1;
            int p = nodes[b].parent;
            if (p < 0) break;
            if (prop_mate) {
                float pv = -v;
                if (nodes[b].mate_score == 0.0f ||
                    (pv >= 50.0f && pv > nodes[b].mate_score) ||
                    (pv <= -50.0f && nodes[b].mate_score < 50.0f && pv < nodes[b].mate_score)) {
                    nodes[b].mate_score = pv;
                }
                // Recompute parent minimax mate state (win propagates immediately; loss only if all legal moves lose)
                int pfc = nodes[p].first_child, pnc = nodes[p].n_children;
                float best_win = -1e30f, worst_loss = -1e30f;
                bool any_win = false, all_loss = (pnc > 0 && pnc == nodes[p].n_legal);
                for (int c = pfc; c < pfc + pnc; ++c) {
                    if (nodes[c].mate_score >= 50.0f) { any_win = true; best_win = std::max(best_win, nodes[c].mate_score); }
                    if (nodes[c].mate_score <= -50.0f) worst_loss = std::max(worst_loss, nodes[c].mate_score);
                    else all_loss = false;
                }
                if (any_win) v = best_win;
                else if (all_loss) v = worst_loss;
                else prop_mate = false;
            } else {
                float pv = -v;
                nodes[b].value_sum += pv;
                nodes[b].val_cnt += 1;
                v = pv;
            }
            b = p;
        }
        if (info_cb && (s == 0 || (s + 1) % 8 == 0)) {
            int64_t el = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t_start).count();
            int fc0 = nodes[0].first_child, nc0 = nodes[0].n_children;
            if (nc0 > 0) {
                int bc = fc0;
                for (int c = fc0 + 1; c < fc0 + nc0; ++c) if (child_q(c) > child_q(bc)) bc = c;
                std::ostringstream is;
                int cp = static_cast<int>(std::lround(child_q(bc) * 600.0f));
                if (std::fabs(child_q(bc)) >= 50.0f) cp = (child_q(bc) > 0 ? 30000 : -30000);
                is << "info depth " << std::max(1, nodes[bc].ply) << " nodes " << sims
                   << " score cp " << cp << " time " << el << " pv " << nodes[bc].move_from_parent.to_uci();
                info_cb(is.str());
            }
        }
    }
    res.nodes_used = std::max(1, sims);
    if (tt && nodes[0].n_children > 0) {
        int fc0 = nodes[0].first_child, nc0 = nodes[0].n_children;
        int bc = fc0;
        for (int c = fc0 + 1; c < fc0 + nc0; ++c) if (nodes[c].visits > nodes[bc].visits) bc = c;
        tt->store(root_board.zobrist_hash(), nodes[bc].tok_from_parent, child_q(bc),
                  static_cast<uint32_t>(nodes[0].visits), static_cast<uint8_t>(std::min(255, sims / 4)), root_top);
    }

    // Root selection: shortest proven winning mate first, else Q + 0.18*prior + 0.08*visit_ratio avoiding proven losses
    int fc = nodes[0].first_child, nc = nodes[0].n_children;
    if (nc <= 0) return;
    int best_c = -1;
    for (int c = fc; c < fc + nc; ++c) {
        if (nodes[c].mate_score >= 50.0f &&
            (best_c < 0 || nodes[c].mate_score > nodes[best_c].mate_score)) {
            best_c = c;
        }
    }
    if (best_c < 0) {
        int total_root_visits = 0;
        for (int c = fc; c < fc + nc; ++c) total_root_visits += nodes[c].visits;
        float inv_v = 1.0f / static_cast<float>(std::max(1, total_root_visits));
        float best_sc = -1e30f;
        for (int c = fc; c < fc + nc; ++c) {
            if (nodes[c].visits <= 0 || nodes[c].mate_score <= -50.0f) continue;
            float sc = child_q(c) + 0.18f * nodes[c].prior + 0.08f * (static_cast<float>(nodes[c].visits) * inv_v);
            if (best_c < 0 || sc > best_sc + 1e-5f ||
                (std::fabs(sc - best_sc) <= 1e-5f && (nodes[c].visits > nodes[best_c].visits ||
                 (nodes[c].visits == nodes[best_c].visits && nodes[c].prior > nodes[best_c].prior)))) {
                best_sc = sc;
                best_c = c;
            }
        }
    }
    if (best_c < 0) {
        best_c = fc;
        for (int c = fc + 1; c < fc + nc; ++c) {
            if (nodes[c].mate_score > nodes[best_c].mate_score) best_c = c;
        }
    }

    // Reorder best move to front of ranked_moves and trace tree PV
    uint16_t chosen_tok = nodes[best_c].tok_from_parent;
    for (size_t i = 0; i < res.ranked_moves.size(); ++i) {
        if (res.ranked_moves[i].tok_id == chosen_tok) {
            std::swap(res.ranked_moves[0], res.ranked_moves[i]);
            break;
        }
    }
    res.pv.clear();
    int pv_cur = best_c;
    while (pv_cur >= 0 && res.pv.size() < 6) {
        res.pv.push_back(nodes[pv_cur].move_from_parent.to_uci());
        if (!nodes[pv_cur].expanded || nodes[pv_cur].n_children <= 0) break;
        int pfc = nodes[pv_cur].first_child, pnc = nodes[pv_cur].n_children;
        int nxt = -1;
        for (int c = pfc; c < pfc + pnc; ++c) {
            if (nodes[c].visits > 0 && (nxt < 0 || nodes[c].visits > nodes[nxt].visits)) nxt = c;
        }
        pv_cur = nxt;
    }
}

static size_t argmax_idx(const std::vector<float>& v) {
    size_t best = 0;
    for (size_t i = 1; i < v.size(); ++i) if (v[i] > v[best]) best = i;
    return best;
}

static uint16_t pick_candidate(BitLoopModel& model, const float* h,
                               const std::vector<uint16_t>& cands) {
    std::vector<float> logits;
    model.score_candidates(h, cands, logits);
    return cands[argmax_idx(logits)];
}

static SearchResult infer_v5_symbolic(BitLoopModel& model, const ChessBoard& board,
                                      const std::array<uint16_t, tok::LAST12_LEN_V5>& last12,
                                      int rep_cnt, int elo, double clk_sec, double base_sec,
                                      bool enable_search, const std::vector<uint64_t>& pos_history,
                                      int32_t fixed_nodes, ZobristTT* tt,
                                      const std::atomic<bool>* stop_flag = nullptr,
                                      int64_t max_ms = 0, const InfoCb& info_cb = nullptr) {
    auto t0 = std::chrono::steady_clock::now();
    SearchResult res;
    auto legal = board.generate_legal();
    if (legal.empty()) return res;

    std::vector<uint16_t> mv_cands;
    mv_cands.reserve(legal.size());
    for (const auto& m : legal) mv_cands.push_back(tok::move_vocab().encode(m.to_uci()));
    std::array<uint16_t, 4> last4 = {last12[8], last12[9], last12[10], last12[11]};

    // Prefill fixed prefix [0..94] ONCE at Ra=2 and snapshot KV/GLA cache.
    uint16_t in95[tok::IN_LEN_V5];
    uint8_t feat64[64];
    board.encode_input_v5(tok::elo_to_tok(elo), tok::clk_to_tok(clk_sec, base_sec), rep_cnt, last12, in95, feat64);
    std::vector<int32_t> prompt(in95, in95 + tok::IN_LEN_V5);
    std::vector<float> main_h;
    std::vector<std::vector<float>> mtp_h;
    int32_t loops = std::min(tok::R_PREFILL_V5, model.cfg.max_loops);
    model.reset_states();
    model.forward_tokens(prompt, 0, loops, false, main_h, mtp_h, feat64);
    res.loops_used = loops;

    // Best 4-ply qsearch reference for refutation classification (<C0..C3>).
    float q_best = -1e9f;
    for (const auto& lm : legal) {
        if (lm.promo != 0 && lm.promo != 5) continue;
        ChessBoard nb = board;
        nb.make_move(lm);
        float q = -qsearch_material(nb, 2, -1e9f, 1e9f);
        if (q > q_best) q_best = q;
    }

    auto last_h = [&](const std::vector<float>& h) {
        return h.data() + (h.size() - static_cast<size_t>(model.cfg.d_model));
    };
    int32_t pos = tok::IN_LEN_V5;
    model.forward_tokens({tok::SYM_D}, pos++, loops, false, main_h, mtp_h);
    std::unordered_set<uint16_t> tabu;
    std::ostringstream ts;
    ts << "<thinking>";
    constexpr int kMaxRounds = 3;
    std::vector<float> draft_logits;
    for (int round = 0; round < kMaxRounds; ++round) {
        std::vector<uint16_t> allowed;
        allowed.reserve(mv_cands.size());
        for (uint16_t id : mv_cands) if (tabu.find(id) == tabu.end()) allowed.push_back(id);
        if (allowed.empty()) allowed = mv_cands;
        model.score_candidates(last_h(main_h), allowed, draft_logits);
        uint16_t d_tok = allowed[argmax_idx(draft_logits)];
        Move d_mv = legal[0];
        for (size_t i = 0; i < legal.size(); ++i) if (mv_cands[i] == d_tok) { d_mv = legal[i]; break; }

        RefuteResult rr = analyze_refutation(board, d_mv, q_best, pos_history);
        ts << " <D> " << d_mv.to_uci() << " <R> " << tok::token_name(rr.r_worst_tok)
           << " " << tok::token_name(rr.c_tok);
        if (pos + 4 >= model.cfg.window_size) break;
        model.forward_tokens({d_tok, tok::SYM_R, rr.r_worst_tok, rr.c_tok}, pos, loops, false, main_h, mtp_h);
        pos += 4;
        float p_halt = model.eval_p_halt(last_h(main_h));
        int64_t el = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        bool stopped = (stop_flag && stop_flag->load(std::memory_order_relaxed)) || (max_ms > 0 && el >= max_ms);
        bool keep_going = (rr.c_tok != tok::SYM_C0) && (round + 1 < kMaxRounds) && !stopped && (pos + 3 < model.cfg.window_size);
        if (rr.c_tok != tok::SYM_C0) tabu.insert(d_tok);
        if (!keep_going && p_halt < 0.5f && round + 1 < kMaxRounds && rr.c_tok != tok::SYM_C0 && !stopped) keep_going = true;
        if (keep_going) {
            ts << " <L>";
            if (info_cb) info_cb("info string " + ts.str());
            model.forward_tokens({tok::SYM_L, tok::SYM_D}, pos, loops, false, main_h, mtp_h);
            pos += 2;
        } else {
            ts << " <H>";
            model.forward_tokens({tok::SYM_H, tok::SYM_M}, pos, loops, false, main_h, mtp_h);
            pos += 2;
            break;
        }
    }

    std::vector<float> mv_logits;
    model.score_candidates(last_h(main_h), mv_cands, mv_logits);
    // Lightly suppress tabu blunder moves if safe alternatives exist
    if (!tabu.empty() && tabu.size() < mv_cands.size()) {
        for (size_t i = 0; i < mv_cands.size(); ++i) if (tabu.find(mv_cands[i]) != tabu.end()) mv_logits[i] -= 8.0f;
    }
    auto probs = softmax_vec(mv_logits);
    res.ranked_moves.reserve(legal.size());
    for (size_t i = 0; i < legal.size(); ++i) res.ranked_moves.push_back({legal[i], mv_cands[i], probs[i]});
    std::sort(res.ranked_moves.begin(), res.ranked_moves.end(),
              [](const MoveProb& a, const MoveProb& b) { return a.prob > b.prob; });
    res.pv = {res.ranked_moves[0].move.to_uci()};

    if (enable_search) {
        Move m_forced;
        if (find_mate_in_1(board, legal, m_forced) || find_mate_in_2(board, legal, m_forced)) {
            std::string muci = m_forced.to_uci();
            uint16_t mtok = tok::move_vocab().encode(muci);
            for (size_t i = 0; i < res.ranked_moves.size(); ++i) {
                if (res.ranked_moves[i].tok_id == mtok) { std::swap(res.ranked_moves[0], res.ranked_moves[i]); break; }
            }
            res.pv = {muci};
            res.nodes_used = 1;
        } else {
            auto puct_probs = softmax_vec(mv_logits, kTpuct);
            std::vector<MoveProb> puct_ranked;
            for (size_t i = 0; i < legal.size(); ++i) puct_ranked.push_back({legal[i], mv_cands[i], puct_probs[i]});
            std::sort(puct_ranked.begin(), puct_ranked.end(),
                      [](const MoveProb& a, const MoveProb& b) { return a.prob > b.prob; });
            std::vector<float> flat_t(5, 0.2f);
            int32_t budget = (fixed_nodes > 0)
                ? fixed_nodes
                : compute_complexity_budget(flat_t, puct_ranked, board.in_check(board.white_to_move), board.material_diff_stm());
            if (budget > 1 && puct_ranked.size() > 1) {
                run_puct_search(model, board, last4, elo, clk_sec, base_sec, budget, 0.0f,
                                pos_history, puct_ranked, res, tt, stop_flag, max_ms, info_cb);
            }
        }
    } else {
        bool fm = false;
        size_t pick = bitloop::select_fast0_move(board, legal, mv_logits, pos_history, fm);
        uint16_t ptok = mv_cands[pick];
        for (size_t i = 0; i < res.ranked_moves.size(); ++i) {
            if (res.ranked_moves[i].tok_id == ptok) { std::swap(res.ranked_moves[0], res.ranked_moves[i]); break; }
        }
        res.pv = {res.ranked_moves[0].move.to_uci()};
        res.nodes_used = 1;
    }
    ts << " <M> " << res.ranked_moves[0].move.to_uci() << " </thinking>";
    res.thinking_str = ts.str();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

static SearchResult infer_position(BitLoopModel& model, const ChessBoard& board,
                                   const std::array<uint16_t, 4>& last4,
                                   int elo, double clk_sec, double base_sec,
                                   bool enable_search = true,
                                   const std::vector<uint64_t>& pos_history = {},
                                   int32_t fixed_nodes = 0,
                                   ZobristTT* tt = nullptr,
                                   const std::array<uint16_t, tok::LAST12_LEN_V5>* last12 = nullptr,
                                   int rep_cnt = 0,
                                   const std::atomic<bool>* stop_flag = nullptr,
                                   int64_t max_ms = 0,
                                   const InfoCb& info_cb = nullptr) {
    if (model.is_gen5) {
        std::array<uint16_t, tok::LAST12_LEN_V5> l12;
        if (last12) l12 = *last12;
        else { l12.fill(tok::PAD); for (int i = 0; i < 4; ++i) l12[8 + i] = last4[i]; }
        return infer_v5_symbolic(model, board, l12, rep_cnt, elo, clk_sec, base_sec,
                                 enable_search, pos_history, fixed_nodes, tt, stop_flag, max_ms, info_cb);
    }
    auto t0 = std::chrono::steady_clock::now();
    SearchResult res;
    auto legal = board.generate_legal();
    if (legal.empty()) return res;

    std::vector<uint16_t> mv_cands;
    mv_cands.reserve(legal.size());
    for (const auto& m : legal) mv_cands.push_back(tok::move_vocab().encode(m.to_uci()));

    uint16_t in78[tok::IN_LEN];
    board.encode_input(tok::elo_to_tok(elo), tok::clk_to_tok(clk_sec, base_sec), last4, in78);
    std::vector<int32_t> prompt(in78, in78 + tok::IN_LEN);

    // Phase A: fixed R_PREFILL=2 on [0..78] (predicts <T_BIN> at 77 and <Rx> at 78)
    std::vector<float> main_h;
    std::vector<std::vector<float>> mtp_h;
    int32_t prefill_loops = std::min(tok::R_PREFILL, model.cfg.max_loops);
    model.reset_states();
    model.forward_tokens(prompt, 0, prefill_loops, false, main_h, mtp_h);

    const int32_t D = model.cfg.d_model;
    std::vector<uint16_t> t_cands = {tok::T_INST, tok::T_FAST, tok::T_MED, tok::T_LONG, tok::T_DEEP};
    std::vector<float> t_logits;
    model.score_candidates(main_h.data() + static_cast<size_t>(tok::IN_LEN - 1) * D, t_cands, t_logits);
    std::vector<float> t_probs = softmax_vec(t_logits);
    res.t_tok = t_cands[argmax_idx(t_logits)];
    res.r_tok = tok::t_tok_to_r_tok(res.t_tok);
    res.loops_used = std::max(1, std::min(model.cfg.max_loops, tok::r_tok_to_loops(res.r_tok)));

    int32_t pos = tok::IN_LEN;
    model.forward_tokens({res.t_tok}, pos++, prefill_loops, false, main_h, mtp_h); // 78: <T_BIN> at fixed R_prefill

    // Phase B: clone state from r=prefill_loops-1 into r=prefill_loops..loops_used-1 (no re-prefill!)
    for (int32_t r = prefill_loops; r < res.loops_used; ++r) {
        for (int32_t i = 0; i < model.cfg.core_layers; ++i) {
            model.core_states[r][i].copy_prefix_from(model.core_states[prefill_loops - 1][i], pos);
        }
    }
    model.forward_tokens({res.r_tok}, pos++, res.loops_used, false, main_h, mtp_h); // 79: <Rx> at R_think

    std::vector<uint16_t> tag_cands = {tok::TAG_QUIET, tok::TAG_CAPTURE, tok::TAG_CHECK, tok::TAG_PROMO, tok::TAG_ENDGAME};
    res.tag_tok = pick_candidate(model, main_h.data(), tag_cands);
    model.forward_tokens({res.tag_tok}, pos++, res.loops_used, false, main_h, mtp_h); // 80: <TAG>

    if (model.is_gen3) {
        std::vector<uint16_t> pos_cands, tac_cands, trd_cands;
        for (uint16_t id = tok::POS_BASE; id < tok::POS_BASE + 11; ++id) pos_cands.push_back(id);
        for (uint16_t id = tok::TAC_BASE; id < tok::TAC_BASE + 6; ++id) tac_cands.push_back(id);
        for (uint16_t id = tok::TRD_BASE; id < tok::TRD_BASE + 7; ++id) trd_cands.push_back(id);
        res.pos_eval_tok = pick_candidate(model, main_h.data(), pos_cands);
        model.forward_tokens({res.pos_eval_tok}, pos++, res.loops_used, false, main_h, mtp_h); // 81: <POS_EVAL>
        res.tac_type_tok = pick_candidate(model, main_h.data(), tac_cands);
        model.forward_tokens({res.tac_type_tok}, pos++, res.loops_used, false, main_h, mtp_h); // 82: <THREAT_TYPE>
    }

    std::vector<uint16_t> threat_cands;
    threat_cands.reserve(65);
    for (uint16_t id = tok::THREAT_BASE; id <= tok::THREAT_NONE; ++id) threat_cands.push_back(id);
    res.threat_tok = pick_candidate(model, main_h.data(), threat_cands);
    model.forward_tokens({res.threat_tok}, pos++, res.loops_used, false, main_h, mtp_h); // 81 (Gen1/2) or 83 (Gen3): <THREAT_SQ>

    if (model.is_gen3) {
        std::vector<uint16_t> trd_cands;
        for (uint16_t id = tok::TRD_BASE; id < tok::TRD_BASE + 7; ++id) trd_cands.push_back(id);
        res.trade_tok = pick_candidate(model, main_h.data(), trd_cands);
        model.forward_tokens({res.trade_tok}, pos++, res.loops_used, false, main_h, mtp_h); // 84: <TRADE>
    }

    model.forward_tokens({tok::CAND}, pos++, res.loops_used, false, main_h, mtp_h); // <CAND>
    res.c1_tok = pick_candidate(model, main_h.data(), mv_cands);
    model.forward_tokens({res.c1_tok}, pos++, res.loops_used, false, main_h, mtp_h); // 83: c1

    std::vector<uint16_t> c2_cands;
    if (mv_cands.size() >= 2) {
        c2_cands.reserve(mv_cands.size() - 1);
        for (uint16_t id : mv_cands) if (id != res.c1_tok) c2_cands.push_back(id);
    } else {
        c2_cands = mv_cands;
    }
    res.c2_tok = pick_candidate(model, main_h.data(), c2_cands);
    model.forward_tokens({res.c2_tok}, pos++, res.loops_used, false, main_h, mtp_h); // 84: c2

    std::vector<uint16_t> ev_cands;
    for (uint16_t id = tok::EV_BASE; id < tok::EV_BASE + 11; ++id) ev_cands.push_back(id);
    std::vector<float> ev_logits;
    model.score_candidates(main_h.data(), ev_cands, ev_logits);
    float root_ev_exp = eval_expect_from_logits(ev_logits);
    res.eval_tok = ev_cands[argmax_idx(ev_logits)];
    model.forward_tokens({res.eval_tok}, pos++, res.loops_used, false, main_h, mtp_h); // 85: <EVAL>

    // 86: <PV> -> main head drafts pv_m1, MTP adapters draft pv_m2..pv_m4
    model.forward_tokens({tok::PV}, pos++, res.loops_used, false, main_h, mtp_h);
    std::vector<std::vector<float>> pv_mtp_h = mtp_h;
    uint16_t pv_toks[4] = {tok::EOS, tok::EOS, tok::EOS, tok::EOS};
    std::vector<std::string> think_pv;

    std::vector<float> pv1_logits;
    model.score_candidates(main_h.data(), mv_cands, pv1_logits);
    size_t pv1_idx = argmax_idx(pv1_logits);
    pv_toks[0] = mv_cands[pv1_idx];
    think_pv.push_back(legal[pv1_idx].to_uci());

    ChessBoard sim = board;
    sim.make_move(legal[pv1_idx]);
    for (size_t m = 0; m < 3 && m < pv_mtp_h.size(); ++m) {
        auto nl = sim.generate_legal();
        if (nl.empty()) break;
        std::vector<uint16_t> nc;
        nc.reserve(nl.size());
        for (const auto& nm : nl) nc.push_back(tok::move_vocab().encode(nm.to_uci()));
        uint16_t best_id = pick_candidate(model, pv_mtp_h[m].data(), nc);
        pv_toks[1 + m] = best_id;
        std::string uci = tok::move_vocab().decode(best_id);
        think_pv.push_back(uci);
        Move mm;
        if (sim.find_uci_move(uci, mm)) sim.make_move(mm);
    }
    for (int k = 0; k < 4; ++k) {
        model.forward_tokens({pv_toks[k]}, pos++, res.loops_used, false, main_h, mtp_h); // 87..90
    }
    model.forward_tokens({tok::THINK_CLOSE}, pos++, res.loops_used, false, main_h, mtp_h); // 91: </thinking>
    model.forward_tokens({tok::MOVE_TOK}, pos++, res.loops_used, false, main_h, mtp_h);    // 92: <MOVE>

    // Final legal move scoring right after <MOVE>
    std::vector<float> mv_logits;
    model.score_candidates(main_h.data(), mv_cands, mv_logits);
    std::vector<float> mv_probs = softmax_vec(mv_logits);
    res.ranked_moves.reserve(legal.size());
    for (size_t i = 0; i < legal.size(); ++i) {
        res.ranked_moves.push_back({legal[i], mv_cands[i], mv_probs[i]});
    }
    std::sort(res.ranked_moves.begin(), res.ranked_moves.end(),
              [](const MoveProb& a, const MoveProb& b) { return a.prob > b.prob; });

    // Build final legal PV rooted at chosen bestmove
    Move best_mv = res.ranked_moves[0].move;
    if (res.ranked_moves[0].tok_id == pv_toks[0]) {
        res.pv = think_pv;
    } else {
        res.pv.push_back(best_mv.to_uci());
        ChessBoard sim2 = board;
        sim2.make_move(best_mv);
        for (size_t m = 0; m < 3 && m < pv_mtp_h.size(); ++m) {
            auto nl = sim2.generate_legal();
            if (nl.empty()) break;
            std::vector<uint16_t> nc;
            nc.reserve(nl.size());
            for (const auto& nm : nl) nc.push_back(tok::move_vocab().encode(nm.to_uci()));
            uint16_t best_id = pick_candidate(model, pv_mtp_h[m].data(), nc);
            std::string uci = tok::move_vocab().decode(best_id);
            res.pv.push_back(uci);
            Move mm;
            if (sim2.find_uci_move(uci, mm)) sim2.make_move(mm);
        }
    }

    // Optional Policy-Guided PUCT Mini-Search driven by <T_BIN> node budget
    if (enable_search) {
        Move m_forced;
        if (find_mate_in_1(board, legal, m_forced) || find_mate_in_2(board, legal, m_forced)) {
            std::string muci = m_forced.to_uci();
            uint16_t mtok = tok::move_vocab().encode(muci);
            for (size_t i = 0; i < res.ranked_moves.size(); ++i) {
                if (res.ranked_moves[i].tok_id == mtok) {
                    std::swap(res.ranked_moves[0], res.ranked_moves[i]);
                    break;
                }
            }
            res.pv = {muci};
            res.nodes_used = 1;
        } else {
            bool in_chk = board.in_check(board.white_to_move);
            std::vector<float> puct_probs = softmax_vec(mv_logits, kTpuct);
            std::vector<MoveProb> puct_ranked;
            puct_ranked.reserve(legal.size());
            for (size_t i = 0; i < legal.size(); ++i) {
                puct_ranked.push_back({legal[i], mv_cands[i], puct_probs[i]});
            }
            std::sort(puct_ranked.begin(), puct_ranked.end(),
                      [](const MoveProb& a, const MoveProb& b) { return a.prob > b.prob; });
            int mat_stm = board.material_diff_stm();
            int32_t budget = (fixed_nodes > 0)
                                 ? fixed_nodes
                                 : compute_complexity_budget(t_probs, puct_ranked, in_chk, mat_stm);
            if (fixed_nodes <= 0 && budget <= 1) {
                ChessBoard qb = board;
                float q_mat = qsearch_material(qb, 4, -1e9f, 1e9f);
                bool opp_threat = false;
                if (!in_chk) {
                    ChessBoard nb = board;
                    nb.white_to_move = !nb.white_to_move;
                    nb.ep_sq = -1;
                    if (-qsearch_material(nb, 2, -1e9f, 1e9f) < static_cast<float>(mat_stm) - 0.5f) opp_threat = true;
                }
                if (q_mat > static_cast<float>(mat_stm) + 0.5f || opp_threat) budget = 12;
            }
            if (budget > 1 && puct_ranked.size() > 1) {
                run_puct_search(model, board, last4, elo, clk_sec, base_sec, budget, root_ev_exp, pos_history, puct_ranked, res);
            } else {
                res.nodes_used = 1;
            }
        }
    }

    std::ostringstream ts;
    ts << "<thinking> " << tok::token_name(res.t_tok) << " " << tok::token_name(res.r_tok)
       << " " << tok::token_name(res.tag_tok);
    if (model.is_gen3) {
        ts << " " << tok::token_name(res.pos_eval_tok)
           << " " << tok::token_name(res.tac_type_tok)
           << " " << tok::token_name(res.threat_tok)
           << " " << tok::token_name(res.trade_tok);
    } else {
        ts << " " << tok::token_name(res.threat_tok);
    }
    ts << " <CAND> " << tok::token_name(res.c1_tok) << " " << tok::token_name(res.c2_tok)
       << " " << tok::token_name(res.eval_tok) << " <PV>";
    for (int k = 0; k < 4; ++k) ts << " " << tok::token_name(pv_toks[k]);
    ts << " </thinking>";
    res.thinking_str = ts.str();
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

static bool apply_moves_str(const std::string& moves_str, ChessBoard& board,
                            std::array<uint16_t, 4>& last4,
                            std::vector<uint64_t>* pos_history = nullptr,
                            std::array<uint16_t, tok::LAST12_LEN_V5>* last12 = nullptr) {
    last4 = {tok::PAD, tok::PAD, tok::PAD, tok::PAD};
    if (last12) last12->fill(tok::PAD);
    if (pos_history) { pos_history->clear(); pos_history->push_back(board.zobrist_hash()); }
    std::istringstream iss(moves_str);
    std::string uci;
    while (iss >> uci) {
        Move mv;
        if (!board.find_uci_move(uci, mv)) return false;
        board.make_move(mv);
        if (pos_history) pos_history->push_back(board.zobrist_hash());
        uint16_t mt = tok::move_vocab().encode(uci);
        last4[0] = last4[1]; last4[1] = last4[2]; last4[2] = last4[3]; last4[3] = mt;
        if (last12) {
            for (int k = 0; k < tok::LAST12_LEN_V5 - 1; ++k) (*last12)[k] = (*last12)[k + 1];
            (*last12)[tok::LAST12_LEN_V5 - 1] = mt;
        }
    }
    return true;
}

static void maybe_human_pace(uint16_t t_tok, double clk_ms, double elapsed_ms) {
    static constexpr int kDelayMs[5] = {10, 35, 85, 180, 300};
    int idx = std::max(0, std::min(4, int(t_tok) - int(tok::T_BASE)));
    double target = kDelayMs[idx];
    if (clk_ms > 0.0) target = std::min(target, clk_ms / 15.0);
    double rem = target - elapsed_ms;
    if (rem > 1.0) std::this_thread::sleep_for(std::chrono::milliseconds(static_cast<int>(rem)));
}

static int run_uci(const std::string& model_path, int elo, bool human_pacing, bool enable_search, size_t hash_mb = 128) {
    BitLoopModel model;
    if (!model.load_bl15(model_path)) {
        std::cerr << "Failed to load model: " << model_path << "\n";
        return 1;
    }
    ZobristTT tt(hash_mb);
    bool ponder_enabled = true;
    ChessBoard board = ChessBoard::startpos();
    std::array<uint16_t, 4> last4 = {tok::PAD, tok::PAD, tok::PAD, tok::PAD};
    std::array<uint16_t, tok::LAST12_LEN_V5> last12;
    last12.fill(tok::PAD);
    std::vector<uint64_t> pos_history = {board.zobrist_hash()};

    std::mutex io_mu;
    std::atomic<bool> stop_flag{false};
    std::thread search_thr;
    auto join_search = [&]() {
        stop_flag.store(true, std::memory_order_relaxed);
        if (search_thr.joinable()) search_thr.join();
    };
    auto emit = [&](const std::string& line) {
        std::lock_guard<std::mutex> lk(io_mu);
        std::cout << line << "\n" << std::flush;
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream iss(line);
        std::string cmd;
        if (!(iss >> cmd)) continue;
        if (cmd == "uci") {
            emit(std::string("id name BitLoop-Chess") + (model.is_gen5 ? "-Gen5" : "") +
                 "\nid author BitLoop"
                 "\noption name Elo type spin default " + std::to_string(elo) + " min 600 max 2500"
                 "\noption name Hash type spin default " + std::to_string(hash_mb) + " min 1 max 1024"
                 "\noption name Ponder type check default true\nuciok");
        } else if (cmd == "setoption") {
            std::string kw, name, vkw, val;
            if (iss >> kw >> name && kw == "name") {
                if (iss >> vkw >> val && vkw == "value") {
                    if (name == "Hash") {
                        join_search();
                        hash_mb = static_cast<size_t>(std::max(1, std::min(1024, std::atoi(val.c_str()))));
                        tt.resize_mb(hash_mb);
                    } else if (name == "Elo") {
                        elo = std::max(600, std::min(2500, std::atoi(val.c_str())));
                    } else if (name == "Ponder") {
                        ponder_enabled = (val == "true" || val == "1");
                    }
                }
            }
        } else if (cmd == "isready") {
            emit("readyok");
        } else if (cmd == "ucinewgame") {
            join_search();
            board = ChessBoard::startpos();
            last4 = {tok::PAD, tok::PAD, tok::PAD, tok::PAD};
            last12.fill(tok::PAD);
            pos_history = {board.zobrist_hash()};
            tt.clear();
            model.reset_states();
        } else if (cmd == "stop") {
            join_search();
        } else if (cmd == "ponderhit") {
            // Ponder already populated ZobristTT; stop ponder thread then leave ready for normal go.
            join_search();
        } else if (cmd == "position") {
            join_search();
            std::string sub;
            iss >> sub;
            if (sub == "startpos") {
                board = ChessBoard::startpos();
                last4 = {tok::PAD, tok::PAD, tok::PAD, tok::PAD};
                last12.fill(tok::PAD);
            } else if (sub == "fen") {
                std::string fen, part;
                for (int i = 0; i < 6 && (iss >> part); ++i) {
                    if (i > 0) fen.push_back(' ');
                    fen += part;
                }
                board.set_fen(fen);
                last4 = {tok::PAD, tok::PAD, tok::PAD, tok::PAD};
                last12.fill(tok::PAD);
            }
            pos_history = {board.zobrist_hash()};
            std::string tok_s;
            while (iss >> tok_s) {
                if (tok_s == "moves") {
                    std::string rest;
                    std::getline(iss, rest);
                    apply_moves_str(rest, board, last4, &pos_history, &last12);
                    break;
                }
            }
        } else if (cmd == "go") {
            join_search();
            double wtime = 180000.0, btime = 180000.0, winc = 0.0, binc = 0.0;
            int64_t movetime = 0;
            bool is_infinite = false, is_ponder = false;
            std::string k;
            while (iss >> k) {
                if (k == "wtime") iss >> wtime;
                else if (k == "btime") iss >> btime;
                else if (k == "winc") iss >> winc;
                else if (k == "binc") iss >> binc;
                else if (k == "movetime") iss >> movetime;
                else if (k == "infinite") is_infinite = true;
                else if (k == "ponder") is_ponder = true;
            }
            stop_flag.store(false, std::memory_order_relaxed);
            ChessBoard snap_b = board;
            auto snap_l4 = last4;
            auto snap_l12 = last12;
            auto snap_hist = pos_history;
            int rep_cnt = std::min(2, std::max(0, static_cast<int>(std::count(snap_hist.begin(), snap_hist.end(), snap_b.zobrist_hash())) - 1));
            double my_ms = snap_b.white_to_move ? wtime : btime;
            int64_t max_ms = 0;
            if (movetime > 0) max_ms = movetime;
            else if (is_infinite || is_ponder) max_ms = 0;
            else max_ms = 0; // bounded by complexity budget inside search

            if (is_ponder && ponder_enabled) {
                // Opponent-root multi-branch ponder: sweep 100% tactical replies via qsearch into ZobristTT, then warm neural priors.
                search_thr = std::thread([&, snap_b, snap_l4, snap_l12, snap_hist, elo, rep_cnt]() {
                    auto opp_legal = snap_b.generate_legal();
                    std::vector<std::pair<int, Move>> tact;
                    for (const auto& om : opp_legal) {
                        ChessBoard nb = snap_b;
                        nb.make_move(om);
                        if ((om.flags & 3) || om.promo || nb.in_check(nb.white_to_move)) {
                            tact.push_back({snap_b.mvv_lva_score(om), om});
                        }
                    }
                    std::sort(tact.begin(), tact.end(), [](const auto& a, const auto& c) { return a.first > c.first; });
                    for (const auto& [sc, om] : tact) {
                        (void)sc;
                        if (stop_flag.load(std::memory_order_relaxed)) return;
                        ChessBoard nb = snap_b;
                        nb.make_move(om);
                        ChessBoard qb = nb;
                        float val = std::max(-0.85f, std::min(0.85f, 0.85f * std::tanh(qsearch_material(qb, 3, -1e9f, 1e9f) / 6.0f)));
                        tt.store(nb.zobrist_hash(), tok::EOS, val, 1, 2, {});
                    }
                    std::vector<Move> order;
                    for (const auto& tp : tact) order.push_back(tp.second);
                    for (const auto& om : opp_legal) if (!((om.flags & 3) || om.promo)) order.push_back(om);
                    for (const auto& om : order) {
                        if (stop_flag.load(std::memory_order_relaxed)) return;
                        ChessBoard nb = snap_b;
                        nb.make_move(om);
                        uint16_t mt = tok::move_vocab().encode(om.to_uci());
                        std::array<uint16_t, 4> nl4 = {snap_l4[1], snap_l4[2], snap_l4[3], mt};
                        auto nl12 = snap_l12;
                        for (int i = 0; i < tok::LAST12_LEN_V5 - 1; ++i) nl12[i] = nl12[i + 1];
                        nl12[tok::LAST12_LEN_V5 - 1] = mt;
                        evaluate_node_fast(model, nb, nl4, elo, 180.0, 180.0, 6, 1, &tt, &nl12, rep_cnt);
                    }
                });
            } else {
                search_thr = std::thread([&, snap_b, snap_l4, snap_l12, snap_hist, elo, rep_cnt, my_ms, max_ms, is_infinite]() {
                    SearchResult res = infer_position(model, snap_b, snap_l4, elo, my_ms / 1000.0, 180.0,
                                                      enable_search, snap_hist, is_infinite ? 120 : 0,
                                                      &tt, &snap_l12, rep_cnt, &stop_flag, max_ms, emit);
                    if (human_pacing && !is_infinite && max_ms == 0) maybe_human_pace(res.t_tok, my_ms, res.elapsed_ms);
                    if (res.pv.empty()) {
                        emit("bestmove 0000");
                    } else {
                        std::ostringstream out;
                        out << "info string " << res.thinking_str << "\n"
                            << "info depth " << res.loops_used
                            << " nodes " << res.nodes_used
                            << " time " << static_cast<int>(res.elapsed_ms)
                            << " hashhits " << tt.hits
                            << " pv";
                        for (const auto& m : res.pv) out << " " << m;
                        out << "\nbestmove " << res.pv[0];
                        if (res.pv.size() >= 2) out << " ponder " << res.pv[1];
                        emit(out.str());
                    }
                });
                // Wait synchronously unless infinite/ponder so sequential UCI callers see deterministic bestmove.
                if (!is_infinite && search_thr.joinable()) search_thr.join();
            }
        } else if (cmd == "quit") {
            join_search();
            break;
        }
    }
    join_search();
    return 0;
}

static int run_match_ab(const std::string& model_path, int n_games, int elo,
                        const std::string& opp_path = "", bool h2h_search = true,
                        int32_t fixed_nodes = 0, int max_plies = 120,
                        int leaf_m1 = -1, int leaf_m2 = -1,
                        int game_start = 0, int game_end = -1) {
    const bool h2h = !opp_path.empty();
    const int32_t nt = h2h ? 1 : 4; // Avoid two spin-barrier pools contending on 4 P-cores
    BitLoopModel model, opp_model;
    if (!model.load_bl15(model_path, nt)) {
        std::cerr << "Failed to load .bl15 model: " << model_path << "\n";
        return 1;
    }
    if (h2h && !opp_model.load_bl15(opp_path, nt)) {
        std::cerr << "Failed to load opponent .bl15 model: " << opp_path << "\n";
        return 1;
    }
    int wins = 0, draws = 0, losses = 0;
    int ww = 0, wd = 0, wl = 0, bw = 0, bd = 0, bl = 0;
    int mates = 0, stales = 0, threefolds = 0, fifty = 0, insuff = 0, limits = 0;
    double limit_mat_sum = 0.0;
    double search_ms = 0.0, nosearch_ms = 0.0;
    int search_moves = 0, nosearch_moves = 0;
    static constexpr int32_t kBuckets[5] = {1, 12, 28, 64, 120};
    std::array<double, 5> bucket_ms{};
    std::array<int, 5> bucket_cnt{};
    std::array<int, 5> tbin_pred_cnt{};
    int printed_mates = 0;
    std::vector<std::string> sample_limit_trace;
    bool sample_limit_white = true;
    int cached_pair = -1;
    std::vector<Move> pair_opening;

    struct EcoOpening { const char* name; const char* moves; };
    static constexpr EcoOpening kEco[30] = {
        {"Italian",       "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5"},
        {"RuyLopez",      "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6"},
        {"SicilianOpen",  "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4"},
        {"French",        "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6"},
        {"CaroKann",      "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4"},
        {"QGD",           "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6"},
        {"KingsIndian",   "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7"},
        {"English",       "c2c4 e7e5 b1c3 g8f6 g2g3 d7d5"},
        {"Scandinavian",  "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5"},
        {"London",        "d2d4 d7d5 g1f3 g8f6 c1f4 c7c5"},
        {"TwoKnights",    "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"},
        {"Petrov",        "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6"},
        {"Scotch",        "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4"},
        {"FourKnights",   "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6"},
        {"Vienna",        "e2e4 e7e5 b1c3 g8f6 f2f4 d7d5"},
        {"SicilianAccDr", "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4"},
        {"SicilianKan",   "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4"},
        {"SicilianAlapin","e2e4 c7c5 c2c3 d7d5 e4d5 d8d5"},
        {"SicilianClosed","e2e4 c7c5 b1c3 b8c6 g2g3 g7g6"},
        {"FrenchAdvance", "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5"},
        {"CaroAdvance",   "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5"},
        {"Pirc",          "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6"},
        {"Alekhine",      "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6"},
        {"Slav",          "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6"},
        {"QGA",           "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6"},
        {"NimzoIndian",   "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4"},
        {"Grunfeld",      "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5"},
        {"Dutch",         "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6"},
        {"Reti",          "g1f3 d7d5 c2c4 d5d4 b2b4 c7c5"},
        {"EnglishSym",    "c2c4 c7c5 b1c3 b8c6 g2g3 g7g6"},
    };
    const int n_eco = 30;
    std::string mode_tag = h2h_search ? "(Search)" : "(--no-search)";
    std::cout << "=== " << (h2h ? ("H2H Match: " + model_path + mode_tag + "[" + leaf_mode_name(leaf_m1, model.has_val_head, model.is_gen5) + "]"
                                  + " vs " + opp_path + mode_tag + "[" + leaf_mode_name(leaf_m2, opp_model.has_val_head, opp_model.is_gen5) + "]")
                                 : ("A/B Match: BitLoop+Search vs BitLoop--no-search"))
              << " (" << n_games << " games, " << n_eco << " ECO pairs, Elo=" << elo
              << ", T_puct=" << kTpuct;
    if (fixed_nodes > 0) std::cout << ", fixed_nodes=" << fixed_nodes;
    std::cout << ", max " << max_plies << " plies) ===\n" << std::flush;

    if (game_end < 0 || game_end > n_games) game_end = n_games;
    game_start = std::max(0, std::min(game_start, game_end));
    ZobristTT tt_a(64), tt_b(64);
    for (int g = game_start; g < game_end; ++g) {
        tt_a.clear();
        tt_b.clear();
        int pair_idx = g / 2;
        const EcoOpening& eco = kEco[pair_idx % n_eco];
        if (pair_idx != cached_pair) {
            cached_pair = pair_idx;
            pair_opening.clear();
            ChessBoard ob = ChessBoard::startpos();
            std::istringstream oiss(eco.moves);
            std::string uci;
            while (oiss >> uci) {
                Move omv;
                if (!ob.find_uci_move(uci, omv)) {
                    std::cerr << "Invalid ECO opening move: " << eco.name << " " << uci << "\n";
                    return 1;
                }
                pair_opening.push_back(omv);
                ob.make_move(omv);
            }
        }
        bool search_is_white = (g % 2 == 0);
        ChessBoard b = ChessBoard::startpos();
        std::array<uint16_t, 4> last4 = {tok::PAD, tok::PAD, tok::PAD, tok::PAD};
        std::array<uint16_t, tok::LAST12_LEN_V5> last12;
        last12.fill(tok::PAD);
        std::vector<uint64_t> pos_history = {board_hash(b)};
        std::vector<std::string> trace;
        for (const auto& omv : pair_opening) {
            trace.push_back(omv.to_uci() + "[O]");
            b.make_move(omv);
            pos_history.push_back(board_hash(b));
            uint16_t omt = tok::move_vocab().encode(omv.to_uci());
            last4 = {last4[1], last4[2], last4[3], omt};
            for (int k = 0; k < tok::LAST12_LEN_V5 - 1; ++k) last12[k] = last12[k + 1];
            last12[tok::LAST12_LEN_V5 - 1] = omt;
        }
        int result = 0; // +1 search win, 0 draw, -1 search loss
        std::string term = "LIMIT";

        for (int ply = static_cast<int>(pair_opening.size()); ply < max_plies; ++ply) {
            auto legal = b.generate_legal();
            if (legal.empty()) {
                if (b.in_check(b.white_to_move)) {
                    term = "MATE";
                    bool white_won = !b.white_to_move;
                    result = (white_won == search_is_white) ? 1 : -1;
                } else {
                    term = "STALE";
                }
                break;
            }
            if (b.halfmove >= 100) { term = "50MOVE"; break; }
            if (is_insufficient_material(b)) { term = "INSUFF"; break; }

            bool use_search = (b.white_to_move == search_is_white);
            bool side_search = h2h ? h2h_search : use_search;
            uint64_t cur_h = board_hash(b);
            int rep_cnt = std::min(2, std::max(0, static_cast<int>(std::count(pos_history.begin(), pos_history.end(), cur_h)) - 1));
            g_leaf_mode = use_search ? leaf_m1 : leaf_m2;
            SearchResult res = infer_position(use_search ? model : (h2h ? opp_model : model),
                                              b, last4, elo, 180.0, 180.0,
                                              side_search,
                                              side_search ? pos_history : std::vector<uint64_t>{},
                                              side_search ? fixed_nodes : 0,
                                              side_search ? (use_search ? &tt_a : &tt_b) : nullptr,
                                              &last12, rep_cnt);
            Move chosen = res.ranked_moves[0].move;
            if (use_search) {
                search_ms += res.elapsed_ms;
                ++search_moves;
                int ti = std::max(0, std::min(4, int(res.t_tok) - int(tok::T_BASE)));
                ++tbin_pred_cnt[ti];
                int bi = (res.nodes_used <= 1) ? 0 : (res.nodes_used <= 12) ? 1 : (res.nodes_used <= 28) ? 2 : (res.nodes_used <= 64) ? 3 : 4;
                bucket_ms[bi] += res.elapsed_ms;
                ++bucket_cnt[bi];
            } else {
                nosearch_ms += res.elapsed_ms;
                ++nosearch_moves;
            }
            if (printed_mates < 2 || sample_limit_trace.empty()) {
                std::ostringstream mvlog;
                mvlog << chosen.to_uci();
                if (use_search) {
                    mvlog << "[" << tok::token_name(res.t_tok) << ":" << res.nodes_used
                          << "n/" << static_cast<int>(std::llround(res.elapsed_ms)) << "ms]";
                }
                trace.push_back(mvlog.str());
            }
            b.make_move(chosen);
            uint64_t nh = board_hash(b);
            pos_history.push_back(nh);
            uint16_t cmt = tok::move_vocab().encode(chosen.to_uci());
            last4 = {last4[1], last4[2], last4[3], cmt};
            for (int k = 0; k < tok::LAST12_LEN_V5 - 1; ++k) last12[k] = last12[k + 1];
            last12[tok::LAST12_LEN_V5 - 1] = cmt;
            if (std::count(pos_history.begin(), pos_history.end(), nh) >= 3) {
                term = "3-FOLD";
                break;
            }
        }
        if (result == 0 && term == "LIMIT") {
            auto legal = b.generate_legal();
            if (legal.empty() && b.in_check(b.white_to_move)) {
                term = "MATE";
                result = (!b.white_to_move == search_is_white) ? 1 : -1;
            }
        }
        if (result > 0) { ++wins; if (search_is_white) ++ww; else ++bw; }
        else if (result < 0) { ++losses; if (search_is_white) ++wl; else ++bl; }
        else { ++draws; if (search_is_white) ++wd; else ++bd; }
        if (term == "MATE") {
            ++mates;
            if (printed_mates < 2) {
                ++printed_mates;
                std::cout << "  [MATE Trace G" << (g + 1) << ", Search=" << (search_is_white ? "W" : "B")
                          << ", result=" << (result > 0 ? "Search WIN" : "NoSearch WIN")
                          << ", plies=" << trace.size() << "]:";
                for (size_t i = 0; i < trace.size(); ++i) std::cout << " " << trace[i];
                std::cout << "\n" << std::flush;
            }
        } else if (term == "STALE") ++stales;
        else if (term == "3-FOLD") ++threefolds;
        else if (term == "50MOVE") ++fifty;
        else if (term == "INSUFF") ++insuff;
        else {
            ++limits;
            int mat = (b.white_to_move == search_is_white) ? b.material_diff_stm() : -b.material_diff_stm();
            limit_mat_sum += mat;
            if (sample_limit_trace.empty()) {
                sample_limit_trace = trace;
                sample_limit_white = search_is_white;
            }
        }

        std::cout << "  G" << std::setw(2) << (g + 1) << "/" << n_games
                  << " [" << std::left << std::setw(12) << eco.name << std::right
                  << "] Search=" << (search_is_white ? "W" : "B")
                  << " -> " << (result > 0 ? "W" : (result < 0 ? "L" : "D"))
                  << " (" << term << ")\n" << std::flush;
    }

    double tot_g = static_cast<double>(std::max(1, wins + draws + losses));
    double p_hat = (wins + 0.5 * draws) / tot_g;
    double var_s = (wins * (1.0 - p_hat) * (1.0 - p_hat) + draws * (0.5 - p_hat) * (0.5 - p_hat) + losses * p_hat * p_hat) / tot_g;
    double se_p = std::sqrt(var_s / tot_g);
    auto p_to_elo = [](double p) {
        double pc = std::max(0.005, std::min(0.995, p));
        return -400.0 * std::log10(1.0 / pc - 1.0);
    };
    double elo_hat = p_to_elo(p_hat);
    double elo_lo = p_to_elo(p_hat - 1.96 * se_p);
    double elo_hi = p_to_elo(p_hat + 1.96 * se_p);
    std::cout << std::fixed << std::setprecision(1);
    std::cout << "\n=== " << (h2h ? "H2H" : "A/B") << " Summary (" << (h2h ? "Model1" : "Search")
              << " perspective, Elo=" << elo << ") ===\n"
              << "  W/D/L: " << wins << " / " << draws << " / " << losses
              << " (score=" << (100.0 * p_hat) << "%, Elo=" << std::showpos << elo_hat << std::noshowpos
              << " [" << std::showpos << elo_lo << ", " << elo_hi << std::noshowpos << "] ±" << (0.5 * (elo_hi - elo_lo)) << ")\n"
              << "  By color: White=" << ww << "/" << wd << "/" << wl << " | Black=" << bw << "/" << bd << "/" << bl << "\n"
              << "  Endings: MATE=" << mates << " STALE=" << stales << " 3-FOLD=" << threefolds
              << " 50MOVE=" << fifty << " INSUFF=" << insuff << " LIMIT=" << limits;
    if (limits > 0) std::cout << " (avg LIMIT mat_diff=" << std::showpos << (limit_mat_sum / limits) << std::noshowpos << ")";
    std::cout << "\n"
              << "  Avg ms/move: " << (h2h ? "Model1=" : "Search=") << (search_moves ? search_ms / search_moves : 0.0)
              << " ms (" << search_moves << " moves) | " << (h2h ? "Opp=" : "NoSearch=")
              << (nosearch_moves ? nosearch_ms / nosearch_moves : 0.0)
              << " ms (" << nosearch_moves << " moves)\n"
              << "  Search latency by ACTUAL node budget:\n";
    static const char* kNames[5] = {"INST", "FAST", "MED", "LONG", "DEEP"};
    for (int i = 0; i < 5; ++i) {
        double avg = bucket_cnt[i] ? (bucket_ms[i] / bucket_cnt[i]) : 0.0;
        std::cout << "    " << std::left << std::setw(5) << kNames[i]
                  << " (" << std::setw(3) << kBuckets[i] << "n): "
                  << std::right << std::setw(6) << bucket_cnt[i] << " moves | avg " << std::setw(6) << avg
                  << " ms | pred <T_" << kNames[i] << ">=" << tbin_pred_cnt[i] << "\n";
    }
    if (mates == 0 && !sample_limit_trace.empty()) {
        std::cout << "  [Sample LIMIT Trace G1, Search=" << (sample_limit_white ? "W" : "B")
                  << ", first 40 plies]:";
        for (size_t i = 0; i < std::min<size_t>(40, sample_limit_trace.size()); ++i) {
            std::cout << " " << sample_limit_trace[i];
        }
        std::cout << "\n";
    }
    return 0;
}

static int run_predict_opp(const std::string& model_path, int elo,
                           const std::string& moves_str, const std::string& fen_str,
                           bool enable_search) {
    BitLoopModel model;
    if (!model.load_bl15(model_path)) {
        std::cerr << "Failed to load .bl15 model: " << model_path << "\n";
        return 1;
    }
    ChessBoard board = ChessBoard::startpos();
    if (!fen_str.empty() && !board.load_fen(fen_str)) {
        std::cerr << "Invalid FEN: " << fen_str << "\n";
        return 1;
    }
    std::array<uint16_t, 4> last4;
    std::vector<uint64_t> pos_history;
    if (!apply_moves_str(moves_str, board, last4, &pos_history)) {
        std::cerr << "Invalid UCI move in --moves list.\n";
        return 1;
    }
    SearchResult res = infer_position(model, board, last4, elo, 180.0, 180.0, enable_search, pos_history);
    double sum_all = 0.0, sum_top3 = 0.0;
    for (const auto& mp : res.ranked_moves) sum_all += mp.prob;
    std::cout << std::fixed << std::setprecision(4);
    std::cout << res.thinking_str << " <MOVE> " << res.ranked_moves[0].move.to_uci() << "\n";
    std::cout << "Predicted think time: " << tok::token_name(res.t_tok)
              << " (" << tok::token_name(res.r_tok) << ", loops=" << res.loops_used
              << ", nodes=" << res.nodes_used << ")\n";
    std::cout << "Top-3 opponent moves (Elo=" << elo << ", legal=" << res.ranked_moves.size()
              << ", total_prob_sum=" << sum_all << "):\n";
    size_t topn = std::min<size_t>(3, res.ranked_moves.size());
    for (size_t i = 0; i < topn; ++i) {
        sum_top3 += res.ranked_moves[i].prob;
        std::cout << "  " << (i + 1) << ". " << res.ranked_moves[i].move.to_uci()
                  << "  prob=" << res.ranked_moves[i].prob << "\n";
    }
    std::cout << "Top-3 prob sum: " << sum_top3 << "\n";
    return 0;
}

static bool verify_kernels(ThreadPool& pool) {
    const int32_t IN_D = 768, OUT_D = 2048, B = 4;
    const float W_SCALE = 0.05f;
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> wdist(-1, 1);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::vector<int8_t> w_raw(static_cast<size_t>(OUT_D) * IN_D);
    for (auto& w : w_raw) w = static_cast<int8_t>(wdist(rng));
    BitLinear bl;
    bl.pack_from_ternary(w_raw.data(), IN_D, OUT_D, W_SCALE);

    AlignedVec<int8_t> qx(static_cast<size_t>(B) * bl.in_pad);
    int32_t x_sums[B]; float x_scales[B];
    for (int32_t b = 0; b < B; ++b) {
        std::vector<float> x(IN_D);
        for (int32_t i = 0; i < IN_D; ++i) x[i] = (b == 3) ? ((i & 1) ? 1.0f : -1.0f) : xdist(rng);
        x_scales[b] = quantize_absmax_i8(x.data(), IN_D, bl.in_pad,
                                         qx.ptr() + static_cast<size_t>(b) * bl.in_pad, x_sums[b]);
    }
    std::vector<float> y_got(static_cast<size_t>(B) * OUT_D, 0.0f);
    bl.forward_quantized(pool, qx.ptr(), bl.in_pad, x_sums, x_scales, B, y_got.data());
    float max_err = 0.0f;
    for (int32_t b = 0; b < B; ++b) {
        float deq_s = x_scales[b] * W_SCALE;
        const int8_t* xp = qx.ptr() + static_cast<size_t>(b) * bl.in_pad;
        for (int32_t r = 0; r < OUT_D; ++r) {
            int32_t acc = 0;
            const int8_t* wrow = w_raw.data() + static_cast<size_t>(r) * IN_D;
            for (int32_t c = 0; c < IN_D; ++c) acc += int32_t(wrow[c]) * int32_t(xp[c]);
            max_err = std::max(max_err, std::fabs(static_cast<float>(acc) * deq_s - y_got[static_cast<size_t>(b) * OUT_D + r]));
        }
    }

    // 1-bit XNOR-Net BitLinear exactness check (512x1408, B=4)
    const int32_t B1_IN = 512, B1_OUT = 1408;
    std::vector<float> w1_fp32(static_cast<size_t>(B1_OUT) * B1_IN);
    for (auto& v : w1_fp32) v = xdist(rng);
    BitLinear bl1;
    bl1.pack_from_fp32_1bit(w1_fp32.data(), B1_IN, B1_OUT);
    AlignedVec<int8_t> qx1(static_cast<size_t>(B) * bl1.in_pad);
    int32_t xs1[B]; float xsc1[B];
    for (int32_t b = 0; b < B; ++b) {
        std::vector<float> x(B1_IN);
        for (int32_t i = 0; i < B1_IN; ++i) x[i] = xdist(rng);
        xsc1[b] = quantize_absmax_i8(x.data(), B1_IN, bl1.in_pad, qx1.ptr() + static_cast<size_t>(b) * bl1.in_pad, xs1[b]);
    }
    std::vector<float> y1(static_cast<size_t>(B) * B1_OUT, 0.0f);
    bl1.forward_quantized(pool, qx1.ptr(), bl1.in_pad, xs1, xsc1, B, y1.data());
    float max_1b_err = 0.0f;
    for (int32_t b = 0; b < B; ++b) {
        const int8_t* xp = qx1.ptr() + static_cast<size_t>(b) * bl1.in_pad;
        for (int32_t r = 0; r < B1_OUT; ++r) {
            int32_t acc = 0;
            const float* wr = w1_fp32.data() + static_cast<size_t>(r) * B1_IN;
            for (int32_t c = 0; c < B1_IN; ++c) acc += (wr[c] >= 0.0f ? 1 : -1) * int32_t(xp[c]);
            float want = static_cast<float>(acc) * (xsc1[b] * bl1.row_scales[r]);
            max_1b_err = std::max(max_1b_err, std::fabs(want - y1[static_cast<size_t>(b) * B1_OUT + r]));
        }
    }

    ModelConfig sc;
    sc.vocab_size = 512; sc.d_model = 768; sc.d_ff = 256; sc.window_size = 16;
    sc.max_loops = 1; sc.num_threads = pool.size();
    BitLoopModel sm; sm.init_random(sc);
    for (int32_t v = 0; v < sc.vocab_size; ++v)
        for (int32_t d = 0; d < sc.d_model; ++d)
            sm.embed_q8[static_cast<size_t>(v) * sc.d_model + d] =
                (v == 0) ? int8_t(-128) : (v == 1 ? int8_t(127) : static_cast<int8_t>((v * 17 + d * 31) % 255 - 127));
    std::vector<float> h_batch(static_cast<size_t>(B) * sc.d_model);
    for (auto& v : h_batch) v = xdist(rng);
    std::vector<float> logits(static_cast<size_t>(B) * sc.vocab_size, 0.0f);
    sm.compute_logits(h_batch.data(), B, logits.data());
    float lm_err = 0.0f;
    for (int32_t b = 0; b < B; ++b) {
        AlignedVec<int8_t> qh(sc.d_model); int32_t hs = 0;
        float hsc = quantize_absmax_i8(h_batch.data() + static_cast<size_t>(b) * sc.d_model, sc.d_model, sc.d_model, qh.ptr(), hs);
        for (int32_t v = 0; v < sc.vocab_size; ++v) {
            int32_t dot = 0;
            const int8_t* row = sm.embed_q8.ptr() + static_cast<size_t>(v) * sc.d_model;
            for (int32_t d = 0; d < sc.d_model; ++d) dot += int32_t(row[d]) * int32_t(qh[d]);
            lm_err = std::max(lm_err, std::fabs(static_cast<float>(dot) * (sm.embed_scales[v] * hsc) - logits[static_cast<size_t>(b) * sc.vocab_size + v]));
        }
    }
    float exp_err = 0.0f;
    for (int i = -200; i <= 200; ++i) {
        float xv = float(i) * 0.1f, r = std::exp(xv);
        exp_err = std::max(exp_err, std::fabs(fast_exp_scalar(xv) - r) / r);
    }
    bool ok = (max_err < 1e-4f) && (max_1b_err < 1e-4f) && (lm_err < 1e-4f) && (exp_err < 1e-5f);
    std::cout << "=== Kernel Exactness Check ===\n"
              << "  SIMD Backend: " << simd_backend_name() << "\n"
              << "  BitLinear 768x2048 (B=4, I2): Max Err = " << std::scientific << max_err << " -> " << (max_err < 1e-4f ? "PASS" : "FAIL") << "\n"
              << "  BitLinear 512x1408 (B=4, 1-bit): Max Err = " << max_1b_err << " -> " << (max_1b_err < 1e-4f ? "PASS" : "FAIL") << "\n"
              << "  lm_head 512x768 (B=4, -128/+127): Max Err = " << lm_err << " -> " << (lm_err < 1e-4f ? "PASS" : "FAIL") << "\n"
              << "  fast_exp [-20,20] Max Rel Err = " << exp_err << std::fixed << " -> " << (exp_err < 1e-5f ? "PASS" : "FAIL") << "\n\n";
    return ok;
}

static int run_bench(int32_t threads) {
    ThreadPool check_pool(threads);
    if (!verify_kernels(check_pool)) return 1;
    check_pool.shutdown();

    ModelConfig cfg;
    cfg.vocab_size = 32768; cfg.d_model = 768; cfg.d_ff = 2048;
    cfg.n_heads = 12; cfg.n_kv_heads = 4; cfg.window_size = 1024;
    cfg.gqa_every = 4; cfg.max_loops = 4; cfg.num_threads = threads;

    std::cout << "Initializing BitLoop Benchmark (threads=" << cfg.num_threads << ")...\n";
    BitLoopModel model;
    model.init_random(cfg);
    model.print_memory_report();

    std::vector<float> main_h;
    std::vector<std::vector<float>> mtp_h;
    std::vector<float> logits(static_cast<size_t>(4) * cfg.vocab_size);
    model.forward_tokens({42}, 0, 2, false, main_h, mtp_h);
    model.compute_logits(main_h.data(), 1, logits.data());

    auto bench = [&](const std::string& label, int32_t batch_tokens, int32_t loops,
                     int32_t start_pos, bool with_lm_head, int32_t steps, double accepted) {
        std::vector<int32_t> tids(batch_tokens, 100);
        auto t0 = std::chrono::steady_clock::now();
        for (int32_t s = 0; s < steps; ++s) {
            model.forward_tokens(tids, start_pos + s * batch_tokens, loops, false, main_h, mtp_h);
            if (with_lm_head) model.compute_logits(main_h.data(), batch_tokens, logits.data());
        }
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "  " << std::left << std::setw(42) << label
                  << std::right << std::setw(6) << std::fixed << std::setprecision(2) << (sec * 1000.0 / steps)
                  << " ms/step | " << std::setw(7) << std::setprecision(1) << (steps * accepted / sec) << " tok/s\n";
    };
    std::cout << "=== CPU Inference Benchmark ===\n";
    bench("B=1, R=2 backbone only",                1, 2,    0, false, 80, 1.0);
    bench("B=1, R=4 backbone only",                1, 4,    0, false, 60, 1.0);
    bench("B=4, R=2 backbone only (~2.5 acc)",     4, 2,    0, false, 60, 2.5);
    bench("B=4, R=4 backbone only (~2.5 acc)",     4, 4,    0, false, 40, 2.5);
    bench("B=1, R=2 + lm_head (short ctx)",        1, 2,    0, true,  60, 1.0);
    bench("B=1, R=4 + lm_head (short ctx)",        1, 4,    0, true,  40, 1.0);
    bench("B=4, R=2 + lm_head (~2.5 acc)",         4, 2,    0, true,  40, 2.5);
    bench("B=4, R=4 + lm_head (~2.5 acc)",         4, 4,    0, true,  30, 2.5);
    bench("B=1, R=4 + lm_head (full 1024 window)", 1, 4, 1024, true,  20, 1.0);
    return 0;
}

} // namespace bitloop

static int run_tactics_check(const std::string& model_path) {
    using namespace bitloop;
    BitLoopModel model;
    if (!model.load_bl15(model_path, 4)) {
        std::cerr << "Failed to load .bl15 model: " << model_path << "\n";
        return 1;
    }
    struct Case { const char* name; const char* fen; const char* expect; const char* expect2; bool negate; };
    static constexpr Case kCases[5] = {
        {"(a) Free Queen",         "4k3/8/8/3q4/8/8/8/3QK3 w - - 0 1",   "d1d5", nullptr, false},
        {"(b) Free Knight",        "6k1/8/8/4n3/8/8/8/4R1K1 w - - 0 1",  "e1e5", nullptr, false},
        {"(c) Avoid poisoned P",   "4k3/8/3q4/8/3p4/8/8/3Q2K1 w - - 0 1","d1d4", nullptr, true},
        {"(d) Mate in 1",          "6k1/5ppp/8/8/8/8/8/3R2K1 w - - 0 1", "d1d8", nullptr, false},
        {"(e) Mate in 2",          "2r3k1/5ppp/8/8/Q7/8/8/4R1K1 w - - 0 1", "e1e8", "a4e8", false},
    };
    int passed = 0;
    std::array<uint16_t, 4> last4 = {tok::PAD, tok::PAD, tok::PAD, tok::PAD};
    std::cout << "=== Tactics Check (" << model_path << ") ===\n";
    for (const auto& tc : kCases) {
        ChessBoard b;
        b.load_fen(tc.fen);
        std::vector<uint64_t> hist = {board_hash(b)};
        SearchResult res = infer_position(model, b, last4, 2500, 180.0, 180.0, true, hist);
        std::string got = res.ranked_moves.empty() ? "0000" : res.ranked_moves[0].move.to_uci();
        bool ok = tc.negate ? (got != tc.expect) : (got == tc.expect || (tc.expect2 && got == tc.expect2));
        if (ok) ++passed;
        std::cout << "  " << std::left << std::setw(22) << tc.name
                  << " got=" << std::setw(5) << got
                  << " expect=" << (tc.negate ? "!" : "") << std::setw(5) << tc.expect
                  << " nodes=" << std::setw(3) << res.nodes_used
                  << " " << static_cast<int>(std::llround(res.elapsed_ms)) << "ms"
                  << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    }
    std::cout << "Tactics summary: " << passed << "/5 PASS\n";
    return (passed == 5) ? 0 : 1;
}

static int run_parity_dump(const std::string& model_path, const std::string& bld_path, const std::string& out_bin) {
    using namespace bitloop;
    BitLoopModel model;
    if (!model.load_bl15(model_path, 1)) return 1;
    std::vector<BldSample> samples;
    if (!load_bld(bld_path, samples) || samples.empty()) return 1;
    const auto& s = samples[0];
    int32_t r_think = tok::r_tok_to_loops(s.tokens[tok::R_TGT_IDX]);
    int32_t r_pre = std::min(tok::R_PREFILL, model.cfg.max_loops);
    int32_t r_th = std::max(1, std::min(model.cfg.max_loops, r_think));
    std::vector<int32_t> pa(s.tokens, s.tokens + tok::PHASE_SPLIT);
    std::vector<float> h_a, h_b;
    std::vector<std::vector<float>> mtp;
    model.reset_states();
    model.forward_tokens(pa, 0, r_pre, false, h_a, mtp);
    for (int32_t r = r_pre; r < r_th; ++r)
        for (int32_t i = 0; i < model.cfg.core_layers; ++i)
            model.core_states[r][i].copy_prefix_from(model.core_states[r_pre - 1][i], tok::PHASE_SPLIT);
    std::vector<float> h_all = h_a;
    for (int32_t t = tok::PHASE_SPLIT; t < tok::SEQ_LEN - 1; ++t) {
        model.forward_tokens({s.tokens[t]}, t, r_th, false, h_b, mtp);
        h_all.insert(h_all.end(), h_b.begin(), h_b.end());
    }
    std::vector<float> logits(static_cast<size_t>(tok::SEQ_LEN - 1) * model.cfg.vocab_size);
    model.compute_logits(h_all.data(), tok::SEQ_LEN - 1, logits.data());
    std::ofstream os(out_bin, std::ios::binary | std::ios::trunc);
    if (!os) return 1;
    os.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
    return static_cast<bool>(os) ? 0 : 1;
}

int main(int argc, char** argv) {
    using namespace bitloop;
    std::string mode = (argc > 1) ? argv[1] : "--bench";
    if (mode == "--parity-dump" && argc >= 5) return run_parity_dump(argv[2], argv[3], argv[4]);
    if (mode == "--bench") {
        int32_t threads = (argc > 2) ? std::max(1, std::atoi(argv[2]))
                                     : std::min(8, std::max(1, int32_t(std::thread::hardware_concurrency())));
        return run_bench(threads);
    }
    if (mode == "--tactics-check") {
        std::string model_path = (argc >= 3) ? argv[2] : "best_chess_v4.bl15";
        return run_tactics_check(model_path);
    }
    if (mode == "--kv-check") {
        std::string model_path = (argc >= 3) ? argv[2] : "best_chess_gen4_1bit.bl18";
        BitLoopModel m;
        if (!m.load_bl15(model_path, 4)) { std::cerr << "Failed to load: " << model_path << "\n"; return 1; }
        ChessBoard b = ChessBoard::startpos();
        std::vector<int32_t> pfx;
        if (m.is_gen5) {
            uint16_t in95[tok::IN_LEN_V5];
            std::array<uint16_t, tok::LAST12_LEN_V5> l12; l12.fill(tok::PAD);
            b.encode_input_v5(tok::ELO_BASE + 6, tok::CLK_OK, 0, l12, in95);
            pfx.assign(in95, in95 + tok::IN_LEN_V5);
        } else {
            uint16_t in78[tok::IN_LEN];
            std::array<uint16_t, 4> l4 = {tok::PAD, tok::PAD, tok::PAD, tok::PAD};
            b.encode_input(tok::ELO_BASE + 6, tok::CLK_OK, l4, in78);
            pfx.assign(in78, in78 + tok::IN_LEN);
        }
        uint8_t feat64[64];
        b.compute_sq_feat_and_safety(feat64, nullptr);
        std::vector<int32_t> tail = {tok::SYM_D, tok::move_vocab().encode("e2e4"), tok::SYM_R, tok::move_vocab().encode("e7e5")};
        int32_t loops = std::min(2, m.cfg.max_loops);
        std::vector<float> h1, h2;
        std::vector<std::vector<float>> mtp;
        m.reset_states();
        m.forward_tokens(pfx, 0, loops, false, h1, mtp, feat64);
        auto snap = m.snapshot_prefix(static_cast<int32_t>(pfx.size()), loops);
        m.forward_tokens(tail, static_cast<int32_t>(pfx.size()), loops, false, h1, mtp);
        m.restore_prefix(snap);
        m.forward_tokens(tail, static_cast<int32_t>(pfx.size()), loops, false, h2, mtp);
        float max_err = 0.0f;
        for (size_t i = 0; i < h1.size(); ++i) max_err = std::max(max_err, std::fabs(h1[i] - h2[i]));
        // Zobrist TT round-trip check
        ZobristTT tt(1);
        MoveProb mp; mp.tok_id = tok::move_vocab().encode("e2e4"); mp.prob = 0.75f;
        tt.store(b.zobrist_hash(), mp.tok_id, 0.25f, 10, 3, {mp});
        auto* e = tt.probe(b.zobrist_hash());
        bool tt_ok = (e && e->best_tok == mp.tok_id && std::fabs(e->value - 0.25f) < 1e-6f && e->visits == 10);
        bool ok = (max_err < 1e-5f) && tt_ok;
        std::cout << "KV-cache snapshot reuse max_err=" << std::scientific << max_err
                  << " | ZobristTT=" << (tt_ok ? "PASS" : "FAIL")
                  << " -> " << (ok ? "PASS" : "FAIL") << "\n";
        return ok ? 0 : 1;
    }
    if (mode == "--uci" && argc >= 3) {
        std::string model_path = argv[2];
        int elo = 2500;
        size_t hash_mb = 128;
        bool human_pacing = false, enable_search = true;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--elo" && i + 1 < argc) elo = std::atoi(argv[++i]);
            else if (a == "--hash" && i + 1 < argc) hash_mb = static_cast<size_t>(std::max(1, std::atoi(argv[++i])));
            else if (a == "--leaf-mode" && i + 1 < argc) g_leaf_mode = parse_leaf_mode(argv[++i]);
            else if (a == "--human-pacing") human_pacing = true;
            else if (a == "--search") enable_search = true;
            else if (a == "--no-search") enable_search = false;
        }
        return run_uci(model_path, elo, human_pacing, enable_search, hash_mb);
    }
    if (mode == "--match-ab" && argc >= 3) {
        int n_games = std::max(1, std::atoi(argv[2]));
        std::string model_path = "best_chess_v4.bl15", opp_path;
        int elo = 2500;
        int32_t fixed_nodes = 0;
        int max_plies = 120;
        int leaf_m1 = -1, leaf_m2 = -1;
        int game_start = 0, game_end = -1;
        bool has_m2 = false;
        bool h2h_search = true;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--elo" && i + 1 < argc) elo = std::atoi(argv[++i]);
            else if (a == "--opp" && i + 1 < argc) opp_path = argv[++i];
            else if (a == "--fixed-nodes" && i + 1 < argc) fixed_nodes = std::max(0, std::atoi(argv[++i]));
            else if (a == "--max-plies" && i + 1 < argc) max_plies = std::max(10, std::atoi(argv[++i]));
            else if (a == "--game-start" && i + 1 < argc) game_start = std::atoi(argv[++i]);
            else if (a == "--game-end" && i + 1 < argc) game_end = std::atoi(argv[++i]);
            else if (a == "--leaf-mode" && i + 1 < argc) leaf_m1 = parse_leaf_mode(argv[++i]);
            else if (a == "--leaf-mode-opp" && i + 1 < argc) { leaf_m2 = parse_leaf_mode(argv[++i]); has_m2 = true; }
            else if (a == "--no-search") h2h_search = false;
            else if (a == "--search") h2h_search = true;
            else model_path = a;
        }
        if (!has_m2) leaf_m2 = leaf_m1;
        return run_match_ab(model_path, n_games, elo, opp_path, h2h_search, fixed_nodes, max_plies, leaf_m1, leaf_m2, game_start, game_end);
    }
    if (mode == "--predict-opp" && argc >= 3) {
        std::string model_path = argv[2];
        int elo = 1500;
        bool enable_search = true;
        std::string moves, fen;
        for (int i = 3; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--elo" && i + 1 < argc) elo = std::atoi(argv[++i]);
            else if (a == "--moves" && i + 1 < argc) moves = argv[++i];
            else if (a == "--fen" && i + 1 < argc) fen = argv[++i];
            else if (a == "--search") enable_search = true;
            else if (a == "--no-search") enable_search = false;
        }
        return run_predict_opp(model_path, elo, moves, fen, enable_search);
    }
    std::cerr << "Usage:\n"
              << "  ./bitloop_engine --bench [threads]\n"
              << "  ./bitloop_engine --uci <model.bl15> [--elo 2500] [--human-pacing] [--search|--no-search]\n"
              << "  ./bitloop_engine --predict-opp <model.bl15> --elo <600..2500> [--fen F] [--moves \"...\"] [--search|--no-search]\n"
              << "  ./bitloop_engine --match-ab <N_games> [model.bl15] [--elo 2500] [--opp opp.bl15] [--no-search] [--fixed-nodes N] [--max-plies M]\n"
              << "  ./bitloop_engine --tactics-check [model.bl15]\n";
    return 1;
}
