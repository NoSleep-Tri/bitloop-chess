#pragma once
// bl19_s3.hpp — Standalone zero-external-tool C++17 BL19 runner for ESP32-S3-N16R8 & host.
// Batches B_TILE=32 tokens per weight load/unpack to minimize Octal PSRAM bandwidth & wakeups.
// Reuses ModelConfig, tok, ChessBoard, math & quant helpers from ../bl_lang.hpp.

#include "../bl_lang.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <vector>

#if defined(ESP_PLATFORM)
#include "esp_heap_caps.h"
#include "esp_memory_utils.h"
#include "esp_timer.h"
#else
#include <chrono>
#endif

#if defined(BL19_USE_S3_PIE)
extern "C" {
int32_t s3_dot_i8_16(const int8_t* w, const int8_t* x, int32_t n_blocks16);
void s3_dot_i8_batch(const int8_t* w_exp, const int8_t* qx, int32_t in_pad,
                     int32_t n_blocks16, int32_t cur, int32_t* out_dots);
}
#endif

namespace bl19s3 {

using bitloop::ChessBoard;
using bitloop::ModelConfig;
using bitloop::Move;
namespace tok = bitloop::tok;

static constexpr int32_t kPrefillWithD = tok::IN_LEN_V5 + 1; // 95 prompt + <D> in 1 pass
static constexpr int32_t kBatchTile = kPrefillWithD;              // 96 -> single weight pass

using ParForFn = void (*)(void* ctx, int32_t n_items, void (*body)(void* body_ctx, int32_t tid, int32_t nt), void* body_ctx);

struct MemStats {
    size_t psram_weights = 0;
    size_t psram_states = 0;
    size_t psram_acts = 0;
    size_t sram_scratch = 0;
    size_t total_psram() const { return psram_weights + psram_states + psram_acts; }
};

struct ProfStats {
    int64_t mm_us = 0;
    int64_t gla_us = 0;
    int64_t gqa_us = 0;
    int64_t other_us = 0;
    void reset() { mm_us = gla_us = gqa_us = other_us = 0; }
};

inline int64_t now_us() {
#if defined(ESP_PLATFORM)
    return esp_timer_get_time();
#else
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

struct MoveProb {
    Move move{};
    uint16_t tok_id = 0;
    float prob = 0.0f;
};

struct RunResult {
    std::vector<MoveProb> ranked;
    std::string thinking;
    ProfStats prof{};
    int32_t loops_used = 0;
    bool forced_mate = false;
};

struct Mat1B {
    int32_t in_dim = 0;
    int32_t in_pad = 0;
    int32_t out_dim = 0;
    const uint8_t* packed = nullptr; // row_bytes = in_pad / 8, 16-byte aligned rows
    const float* row_scales = nullptr;
};

struct Block1B {
    bool is_gqa = false;
    const float* norm_attn = nullptr;
    const float* norm_ffn = nullptr;
    const float* rel_bias = nullptr; // [H * 15 * 15] if is_gqa
    Mat1B w_q, w_k, w_v, w_o, w_gate_alpha;
    Mat1B w_ff_gate, w_ff_up, w_ff_down;
};

struct BlobReader {
    const uint8_t* p = nullptr;
    size_t len = 0;
    size_t off = 0;

    bool read_raw(void* dst, size_t n) {
        if (n > len || off > len - n) return false;
        if (n > 0) std::memcpy(dst, p + off, n);
        off += n;
        return true;
    }

    template <typename T>
    bool read_val(T& out) { return read_raw(&out, sizeof(T)); }

    bool skip(size_t n) {
        if (n > len || off > len - n) return false;
        off += n;
        return true;
    }
};

struct F32SliceSpec {
    size_t off_bytes = 0;
    size_t count = 0;
};

inline void* alloc16(size_t bytes, bool prefer_psram) {
    if (bytes == 0) return nullptr;
    size_t rounded = (bytes + 15u) & ~size_t(15u);
#if defined(ESP_PLATFORM)
    uint32_t caps = (prefer_psram ? MALLOC_CAP_SPIRAM : MALLOC_CAP_INTERNAL) | MALLOC_CAP_8BIT;
    void* ptr = heap_caps_aligned_alloc(16, rounded, caps);
    if (!ptr && !prefer_psram) ptr = heap_caps_aligned_alloc(16, rounded, MALLOC_CAP_8BIT);
    return ptr;
#else
    (void)prefer_psram;
    return std::aligned_alloc(16, rounded);
#endif
}

inline void free16(void* p) {
#if defined(ESP_PLATFORM)
    heap_caps_free(p);
#else
    std::free(p);
#endif
}

// 2 KB LUT: each packed byte -> 8 int8 {-1, +1} weights (bit 1 => +1, bit 0 => -1).
alignas(16) inline int8_t g_lut8[256][8];
alignas(16) inline float g_sig_lut[513]; // [-8, +8] step 1/32, max lerp error < 1e-4
inline bool g_lut8_ready = false;

inline void init_lut8() {
    if (g_lut8_ready) return;
    for (int m = 0; m < 256; ++m) {
        for (int b = 0; b < 8; ++b) {
            g_lut8[m][b] = (m & (1 << b)) ? int8_t(1) : int8_t(-1);
        }
    }
    for (int i = 0; i <= 512; ++i) {
        float x = -8.0f + static_cast<float>(i) * 0.03125f;
        g_sig_lut[i] = 1.0f / (1.0f + std::exp(-x));
    }
    g_lut8_ready = true;
}

inline void unpack_row_1b(const uint8_t* w_row, int32_t in_dim, int8_t* w_exp_sram) {
    const int32_t n_bytes = (in_dim + 7) >> 3;
    for (int32_t i = 0; i < n_bytes; ++i) {
        std::memcpy(w_exp_sram + (i << 3), g_lut8[w_row[i]], 8);
    }
#if defined(BL19_USE_S3_PIE)
    const int32_t n_pad16 = (in_dim + 15) & ~15;
    if ((n_bytes << 3) < n_pad16) {
        std::memset(w_exp_sram + (n_bytes << 3), 0, static_cast<size_t>(n_pad16 - (n_bytes << 3)));
    }
#endif
}

inline int32_t dot_expanded_row(const int8_t* w_exp, const int8_t* qx, int32_t in_dim) {
#if defined(BL19_USE_S3_PIE)
    const int32_t n_pad16 = (in_dim + 15) & ~15;
    return s3_dot_i8_16(w_exp, qx, n_pad16 >> 4);
#else
    int32_t acc = 0;
    for (int32_t i = 0; i < in_dim; ++i) acc += w_exp[i] * qx[i];
    return acc;
#endif
}

inline float fast_exp_s3(float x) {
    x = std::max(-87.0f, std::min(87.0f, x));
    float t = x * 1.4426950408889634f;
    int32_t ni = static_cast<int32_t>(t + (t >= 0.0f ? 0.5f : -0.5f));
    float n = static_cast<float>(ni);
    float r = x - n * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    int32_t e = (ni + 127) << 23;
    float pow2n;
    std::memcpy(&pow2n, &e, sizeof(float));
    return p * pow2n;
}

inline float sigmoid_s3(float x) {
    if (x <= -8.0f) return 0.0f;
    if (x >= 8.0f) return 1.0f;
    float p = (x + 8.0f) * 32.0f;
    int32_t i = static_cast<int32_t>(p);
    float f = p - static_cast<float>(i);
    float a = g_sig_lut[i];
    return a + f * (g_sig_lut[i + 1] - a);
}
inline float silu_s3(float x) { return x * sigmoid_s3(x); }

inline float quantize_i8_s3(const float* x, int32_t in_dim, int32_t in_pad,
                            int8_t* dst, int32_t& x_sum_out) {
    float amax = 0.0f;
    for (int32_t i = 0; i < in_dim; ++i) {
        float a = std::fabs(x[i]);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        std::memset(dst, 0, static_cast<size_t>(in_pad));
        x_sum_out = 0;
        return 0.0f;
    }
    float inv = 127.0f / amax;
    int32_t sum = 0;
    for (int32_t i = 0; i < in_dim; ++i) {
        float v = x[i] * inv;
        int32_t q = static_cast<int32_t>(v + (v >= 0.0f ? 0.5f : -0.5f));
        q = std::max(int32_t(-127), std::min(int32_t(127), q));
        dst[i] = static_cast<int8_t>(q);
        sum += q;
    }
    if (in_dim < in_pad) std::memset(dst + in_dim, 0, static_cast<size_t>(in_pad - in_dim));
    x_sum_out = sum;
    return amax / 127.0f;
}

struct Bl19Runner {
    ModelConfig cfg{};
    MemStats mem{};
    mutable ProfStats prof{};
    ParForFn par_for = nullptr;
    void* par_ctx = nullptr;

    // Backing allocations (contiguous 16-byte aligned PSRAM blocks + SRAM scratch)
    uint8_t* buf_packed = nullptr;
    uint8_t* buf_embed = nullptr;
    float* buf_f32w = nullptr;
    float* buf_gla_states = nullptr;
    float* buf_kv_states = nullptr;
    float* buf_acts = nullptr;   // x, inj, q (B_max) + xn, k, v, a (kBatchTile) + fg, fu (kBatchTile)
    float* buf_rope = nullptr;   // precomputed cos/sin [window_size * Hd / 2] each
    uint8_t* buf_sram = nullptr; // qx, w_exp[2], out_blk[2], scores[2], kv_sram[2]

    const float* rope_cos = nullptr;
    const float* rope_sin = nullptr;

    // Weight pointers into backing allocations
    const int8_t* embed_q8 = nullptr;
    const float* embed_scales = nullptr;
    const float* rank_emb = nullptr;
    const float* file_emb = nullptr;
    const float* atk_emb = nullptr;
    const float* def_emb = nullptr;
    const float* pin_emb = nullptr;
    const float* undef_emb = nullptr;
    const float* final_norm = nullptr;
    const float* halt_w = nullptr;
    float halt_b = 0.0f;
    bool has_val_head = false;
    const float* val_w = nullptr;
    float val_b = 0.0f;
    Mat1B w_inject{};
    std::vector<Block1B> prelude, core, coda;

    // State layout: pre[PRE] + core[R_PREFILL_V5][CORE] + coda[CODA]
    std::vector<float*> pre_gla, coda_gla;
    std::vector<std::vector<float*>> core_gla, core_k, core_v;
    int32_t max_loops_alloc = 0;

    // PSRAM activation buffers
    int32_t b_max = kPrefillWithD;
    int32_t d_pad = 0;
    int32_t ff_pad = 0;
    int32_t max_pad = 0;
    float* act_x = nullptr;
    float* act_inj = nullptr;
    float* act_q = nullptr;
    float* act_xn = nullptr;
    float* act_k = nullptr;
    float* act_v = nullptr;
    float* act_a = nullptr;
    float* act_fg = nullptr;
    float* act_fu = nullptr;

    // SRAM scratch buffers
    int8_t* sram_qx = nullptr;
    int8_t* sram_wexp[2] = {nullptr, nullptr};
    int32_t* sram_xs = nullptr;
    float* sram_xsc = nullptr;
    float* sram_scores[2] = {nullptr, nullptr};
    float* sram_out_blk[2] = {nullptr, nullptr};
    int32_t* sram_dots[2] = {nullptr, nullptr};
    float* sram_k_kv[2] = {nullptr, nullptr};
    float* sram_v_kv[2] = {nullptr, nullptr};

    bool sram_is_internal() const {
#if defined(ESP_PLATFORM)
        return buf_sram && esp_ptr_internal(buf_sram);
#else
        return buf_sram != nullptr;
#endif
    }

    ~Bl19Runner() { release(); }

    void release() {
        free16(buf_packed); buf_packed = nullptr;
        free16(buf_embed);  buf_embed = nullptr;
        free16(buf_f32w);   buf_f32w = nullptr;
        free16(buf_gla_states); buf_gla_states = nullptr;
        free16(buf_kv_states);  buf_kv_states = nullptr;
        free16(buf_acts);   buf_acts = nullptr;
        free16(buf_rope);   buf_rope = nullptr;
        free16(buf_sram);   buf_sram = nullptr;
        prelude.clear(); core.clear(); coda.clear();
        pre_gla.clear(); coda_gla.clear(); core_gla.clear(); core_k.clear(); core_v.clear();
        has_val_head = false; val_w = nullptr; val_b = 0.0f;
        mem = {};
    }

    static size_t align16_sz(size_t n) { return (n + 15u) & ~size_t(15u); }

    bool load_from_blob(const uint8_t* blob, size_t blob_len) {
        release();
        init_lut8();
        if (!blob || blob_len < 72) return false;

        BlobReader r{blob, blob_len, 0};
        char magic[4] = {};
        if (!r.read_raw(magic, 4)) return false;
        const bool is_bl20 = (std::memcmp(magic, "BL20", 4) == 0);
        if (!is_bl20 && std::memcmp(magic, "BL19", 4) != 0) return false;
        if (!r.read_val(cfg)) return false;
        if (cfg.vocab_size <= 0 || cfg.d_model <= 0 || cfg.d_ff <= 0 || cfg.n_heads <= 0 ||
            cfg.n_kv_heads <= 0 || cfg.d_model % cfg.n_heads != 0 ||
            cfg.n_heads % cfg.n_kv_heads != 0 || cfg.prelude_layers < 0 ||
            cfg.core_layers <= 0 || cfg.coda_layers < 0 || cfg.max_loops <= 0 ||
            cfg.window_size < tok::IN_LEN_V5 || cfg.mtp_heads < 0) return false;

        const int32_t D = cfg.d_model, FF = cfg.d_ff, V = cfg.vocab_size, H = cfg.n_heads;
        d_pad = ((D + 127) / 128) * 128;
        ff_pad = ((FF + 127) / 128) * 128;
        max_pad = std::max(d_pad, ff_pad);
        max_loops_alloc = std::min(tok::R_PREFILL_V5, cfg.max_loops);

        const size_t emb_bytes = static_cast<size_t>(V) * D;
        size_t emb_off = r.off;
        if (!r.skip(emb_bytes)) return false;
        size_t emb_sc_off = r.off;
        if (!r.skip(static_cast<size_t>(V) * sizeof(float))) return false;

        size_t total_packed = 0;
        size_t total_f32 = static_cast<size_t>(V);

        auto scan_f32 = [&](size_t expected, F32SliceSpec& sp) -> bool {
            uint64_t n = 0;
            if (!r.read_val(n)) return false;
            if (expected > 0 && n != expected) return false;
            if (n > (blob_len - r.off) / sizeof(float)) return false;
            sp.off_bytes = r.off;
            sp.count = static_cast<size_t>(n);
            total_f32 += sp.count;
            return r.skip(sp.count * sizeof(float));
        };

        struct MatSpec {
            int32_t in_d = 0, out_d = 0, in_pad = 0;
            size_t scales_off = 0, packed_off = 0, packed_sz = 0;
        };
        auto scan_mat = [&](MatSpec& ms) -> bool {
            if (!r.read_val(ms.in_d) || !r.read_val(ms.out_d)) return false;
            if (ms.in_d <= 0 || ms.out_d <= 0) return false;
            ms.in_pad = ((ms.in_d + 127) / 128) * 128;
            if (ms.out_d > static_cast<int32_t>((blob_len - r.off) / sizeof(float))) return false;
            ms.scales_off = r.off;
            total_f32 += static_cast<size_t>(ms.out_d);
            if (!r.skip(static_cast<size_t>(ms.out_d) * sizeof(float))) return false;
            uint64_t sz = 0;
            if (!r.read_val(sz)) return false;
            uint64_t expect = static_cast<uint64_t>(ms.out_d) * static_cast<uint64_t>(ms.in_pad / 8);
            if (sz != expect || sz > blob_len - r.off) return false;
            ms.packed_off = r.off;
            ms.packed_sz = static_cast<size_t>(sz);
            total_packed += align16_sz(ms.packed_sz);
            return r.skip(ms.packed_sz);
        };

        F32SliceSpec s_rank, s_file, s_atk, s_def, s_pin, s_undef, s_final, s_haltw, s_haltb, s_valw, s_valb;
        if (!scan_f32(static_cast<size_t>(8) * D, s_rank) ||
            !scan_f32(static_cast<size_t>(8) * D, s_file) ||
            !scan_f32(static_cast<size_t>(5) * D, s_atk) ||
            !scan_f32(static_cast<size_t>(5) * D, s_def) ||
            !scan_f32(static_cast<size_t>(2) * D, s_pin) ||
            !scan_f32(static_cast<size_t>(2) * D, s_undef)) return false;

        struct BlockSpec {
            bool is_gqa = false;
            F32SliceSpec norm_attn, norm_ffn, rel_bias;
            MatSpec w_q, w_k, w_v, w_o, w_ga, w_fg, w_fu, w_fd;
        };
        auto scan_block = [&](BlockSpec& bs, bool gqa) -> bool {
            bs.is_gqa = gqa;
            if (!scan_f32(D, bs.norm_attn) || !scan_f32(D, bs.norm_ffn)) return false;
            if (gqa && !scan_f32(static_cast<size_t>(H) * 15 * 15, bs.rel_bias)) return false;
            if (!scan_mat(bs.w_q) || !scan_mat(bs.w_k) || !scan_mat(bs.w_v) || !scan_mat(bs.w_o)) return false;
            if (!gqa && !scan_mat(bs.w_ga)) return false;
            if (!scan_mat(bs.w_fg) || !scan_mat(bs.w_fu) || !scan_mat(bs.w_fd)) return false;
            return true;
        };

        std::vector<BlockSpec> pre_sp(cfg.prelude_layers), core_sp(cfg.core_layers), coda_sp(cfg.coda_layers);
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) if (!scan_block(pre_sp[i], false)) return false;
        for (int32_t i = 0; i < cfg.core_layers; ++i) if (!scan_block(core_sp[i], cfg.is_gqa_layer(i))) return false;
        for (int32_t i = 0; i < cfg.coda_layers; ++i) if (!scan_block(coda_sp[i], false)) return false;

        MatSpec inj_sp;
        if (!scan_mat(inj_sp) || !scan_f32(D, s_final)) return false;

        // Skip mtp_adapters without loading into RAM (validated bounds).
        for (int32_t m = 0; m < cfg.mtp_heads; ++m) {
            int32_t in_d = 0, out_d = 0;
            if (!r.read_val(in_d) || !r.read_val(out_d) || in_d <= 0 || out_d <= 0) return false;
            if (!r.skip(static_cast<size_t>(out_d) * sizeof(float))) return false;
            uint64_t sz = 0;
            if (!r.read_val(sz)) return false;
            int32_t pad = ((in_d + 127) / 128) * 128;
            if (sz != static_cast<uint64_t>(out_d) * static_cast<uint64_t>(pad / 8)) return false;
            if (!r.skip(static_cast<size_t>(sz))) return false;
        }
        if (!scan_f32(D, s_haltw) || !scan_f32(1, s_haltb)) return false;
        if (is_bl20 && (!scan_f32(D, s_valw) || !scan_f32(1, s_valb))) return false;

        buf_embed = static_cast<uint8_t*>(alloc16(emb_bytes, true));
        buf_packed = static_cast<uint8_t*>(alloc16(total_packed, true));
        buf_f32w = static_cast<float*>(alloc16(total_f32 * sizeof(float), true));
        if (!buf_embed || !buf_packed || !buf_f32w) { release(); return false; }

        std::memcpy(buf_embed, blob + emb_off, emb_bytes);
        embed_q8 = reinterpret_cast<const int8_t*>(buf_embed);

        size_t fcur = 0, pcur = 0;
        std::memcpy(buf_f32w + fcur, blob + emb_sc_off, static_cast<size_t>(V) * sizeof(float));
        embed_scales = buf_f32w + fcur;
        fcur += static_cast<size_t>(V);

        auto copy_f32 = [&](const F32SliceSpec& sp) -> const float* {
            const float* out = buf_f32w + fcur;
            std::memcpy(buf_f32w + fcur, blob + sp.off_bytes, sp.count * sizeof(float));
            fcur += sp.count;
            return out;
        };
        auto copy_mat = [&](const MatSpec& ms) -> Mat1B {
            Mat1B m;
            m.in_dim = ms.in_d;
            m.in_pad = ms.in_pad;
            m.out_dim = ms.out_d;
            float* sc = buf_f32w + fcur;
            std::memcpy(sc, blob + ms.scales_off, static_cast<size_t>(ms.out_d) * sizeof(float));
            fcur += static_cast<size_t>(ms.out_d);
            m.row_scales = sc;
            uint8_t* pk = buf_packed + pcur;
            std::memcpy(pk, blob + ms.packed_off, ms.packed_sz);
            pcur += align16_sz(ms.packed_sz);
            m.packed = pk;
            return m;
        };

        rank_emb = copy_f32(s_rank);
        file_emb = copy_f32(s_file);
        atk_emb = copy_f32(s_atk);
        def_emb = copy_f32(s_def);
        pin_emb = copy_f32(s_pin);
        undef_emb = copy_f32(s_undef);

        auto copy_block = [&](const BlockSpec& bs, Block1B& blk) {
            blk.is_gqa = bs.is_gqa;
            blk.norm_attn = copy_f32(bs.norm_attn);
            blk.norm_ffn = copy_f32(bs.norm_ffn);
            if (bs.is_gqa) blk.rel_bias = copy_f32(bs.rel_bias);
            blk.w_q = copy_mat(bs.w_q);
            blk.w_k = copy_mat(bs.w_k);
            blk.w_v = copy_mat(bs.w_v);
            blk.w_o = copy_mat(bs.w_o);
            if (!bs.is_gqa) blk.w_gate_alpha = copy_mat(bs.w_ga);
            blk.w_ff_gate = copy_mat(bs.w_fg);
            blk.w_ff_up = copy_mat(bs.w_fu);
            blk.w_ff_down = copy_mat(bs.w_fd);
        };

        prelude.resize(cfg.prelude_layers);
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) copy_block(pre_sp[i], prelude[i]);
        core.resize(cfg.core_layers);
        for (int32_t i = 0; i < cfg.core_layers; ++i) copy_block(core_sp[i], core[i]);
        coda.resize(cfg.coda_layers);
        for (int32_t i = 0; i < cfg.coda_layers; ++i) copy_block(coda_sp[i], coda[i]);

        w_inject = copy_mat(inj_sp);
        final_norm = copy_f32(s_final);
        halt_w = copy_f32(s_haltw);
        halt_b = copy_f32(s_haltb)[0];
        if (is_bl20) {
            val_w = copy_f32(s_valw);
            val_b = copy_f32(s_valb)[0];
            has_val_head = true;
        }

        const int32_t Hd = cfg.head_dim();
        const size_t gla_elems = static_cast<size_t>(H) * Hd * Hd;
        const size_t kv_dim = static_cast<size_t>(cfg.n_kv_heads) * Hd;
        const size_t kv_elems = static_cast<size_t>(cfg.window_size) * kv_dim;

        size_t n_gla = static_cast<size_t>(cfg.prelude_layers + cfg.coda_layers);
        size_t n_gqa_core = 0, n_gla_core = 0;
        for (int32_t i = 0; i < cfg.core_layers; ++i) {
            if (core[i].is_gqa) ++n_gqa_core; else ++n_gla_core;
        }
        n_gla += static_cast<size_t>(max_loops_alloc) * n_gla_core;
        size_t n_kv = static_cast<size_t>(max_loops_alloc) * n_gqa_core;

        buf_gla_states = static_cast<float*>(alloc16(n_gla * gla_elems * sizeof(float), true));
        buf_kv_states = static_cast<float*>(alloc16(n_kv * 2 * kv_elems * sizeof(float), true));
        if ((n_gla > 0 && !buf_gla_states) || (n_kv > 0 && !buf_kv_states)) { release(); return false; }

        size_t gc = 0, kc = 0;
        pre_gla.resize(cfg.prelude_layers);
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) { pre_gla[i] = buf_gla_states + gc * gla_elems; ++gc; }
        core_gla.assign(max_loops_alloc, std::vector<float*>(cfg.core_layers, nullptr));
        core_k.assign(max_loops_alloc, std::vector<float*>(cfg.core_layers, nullptr));
        core_v.assign(max_loops_alloc, std::vector<float*>(cfg.core_layers, nullptr));
        for (int32_t lp = 0; lp < max_loops_alloc; ++lp) {
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                if (core[i].is_gqa) {
                    core_k[lp][i] = buf_kv_states + kc * kv_elems; ++kc;
                    core_v[lp][i] = buf_kv_states + kc * kv_elems; ++kc;
                } else {
                    core_gla[lp][i] = buf_gla_states + gc * gla_elems; ++gc;
                }
            }
        }
        coda_gla.resize(cfg.coda_layers);
        for (int32_t i = 0; i < cfg.coda_layers; ++i) { coda_gla[i] = buf_gla_states + gc * gla_elems; ++gc; }

        // PSRAM activation buffers: 3 * [b_max, D] + 4 * [kBatchTile, D] + 2 * [kBatchTile, FF]
        const size_t bD = static_cast<size_t>(b_max) * D;
        const size_t tD = static_cast<size_t>(kBatchTile) * D;
        const size_t tF = static_cast<size_t>(kBatchTile) * FF;
        const size_t acts_elems = 3 * bD + 4 * tD + 2 * tF;
        buf_acts = static_cast<float*>(alloc16(acts_elems * sizeof(float), true));
        if (!buf_acts) { release(); return false; }
        size_t aoff = 0;
        act_x   = buf_acts + aoff; aoff += bD;
        act_inj = buf_acts + aoff; aoff += bD;
        act_q   = buf_acts + aoff; aoff += bD;
        act_xn  = buf_acts + aoff; aoff += tD;
        act_k   = buf_acts + aoff; aoff += tD;
        act_v   = buf_acts + aoff; aoff += tD;
        act_a   = buf_acts + aoff; aoff += tD;
        act_fg  = buf_acts + aoff; aoff += tF;
        act_fu  = buf_acts + aoff; aoff += tF;

        // Precompute RoPE cos/sin table once (eliminates ~110k libm pow/cos/sin calls per move)
        const int32_t half_hd = Hd / 2;
        const size_t rope_elems = static_cast<size_t>(cfg.window_size) * half_hd;
        buf_rope = static_cast<float*>(alloc16(2 * rope_elems * sizeof(float), true));
        if (!buf_rope) { release(); return false; }
        rope_cos = buf_rope;
        rope_sin = buf_rope + rope_elems;
        for (int32_t i = 0; i < half_hd; ++i) {
            float freq = 1.0f / std::pow(cfg.rope_theta, static_cast<float>(i * 2) / static_cast<float>(Hd));
            for (int32_t pos = 0; pos < cfg.window_size; ++pos) {
                float ang = static_cast<float>(pos) * freq;
                buf_rope[static_cast<size_t>(pos) * half_hd + i] = std::cos(ang);
                buf_rope[rope_elems + static_cast<size_t>(pos) * half_hd + i] = std::sin(ang);
            }
        }

        // Internal SRAM scratch (~116 KB total with g_lut8 & per-core GQA KV SRAM staging)
        size_t s_off = 0;
        auto take = [&](size_t bytes) -> size_t {
            size_t o = s_off;
            s_off += align16_sz(bytes);
            return o;
        };
        size_t o_qx = take(static_cast<size_t>(kBatchTile) * max_pad);
        size_t o_w0 = take(static_cast<size_t>(max_pad));
        size_t o_w1 = take(static_cast<size_t>(max_pad));
        size_t o_xs = take(static_cast<size_t>(kBatchTile) * sizeof(int32_t));
        size_t o_xc = take(static_cast<size_t>(kBatchTile) * sizeof(float));
        size_t o_s0 = take(static_cast<size_t>(cfg.window_size) * sizeof(float));
        size_t o_s1 = take(static_cast<size_t>(cfg.window_size) * sizeof(float));
        size_t o_ob0 = take(static_cast<size_t>(kBatchTile) * 8 * sizeof(float));
        size_t o_ob1 = take(static_cast<size_t>(kBatchTile) * 8 * sizeof(float));
        size_t o_d0 = take(static_cast<size_t>(kBatchTile) * sizeof(int32_t));
        size_t o_d1 = take(static_cast<size_t>(kBatchTile) * sizeof(int32_t));
        size_t kv_stage_bytes = static_cast<size_t>(cfg.window_size) * Hd * sizeof(float);
        size_t o_k0 = take(kv_stage_bytes);
        size_t o_k1 = take(kv_stage_bytes);
        size_t o_v0 = take(kv_stage_bytes);
        size_t o_v1 = take(kv_stage_bytes);

        buf_sram = static_cast<uint8_t*>(alloc16(s_off, false));
        if (!buf_sram) { release(); return false; }
        sram_qx = reinterpret_cast<int8_t*>(buf_sram + o_qx);
        sram_wexp[0] = reinterpret_cast<int8_t*>(buf_sram + o_w0);
        sram_wexp[1] = reinterpret_cast<int8_t*>(buf_sram + o_w1);
        sram_xs = reinterpret_cast<int32_t*>(buf_sram + o_xs);
        sram_xsc = reinterpret_cast<float*>(buf_sram + o_xc);
        sram_scores[0] = reinterpret_cast<float*>(buf_sram + o_s0);
        sram_scores[1] = reinterpret_cast<float*>(buf_sram + o_s1);
        sram_out_blk[0] = reinterpret_cast<float*>(buf_sram + o_ob0);
        sram_out_blk[1] = reinterpret_cast<float*>(buf_sram + o_ob1);
        sram_dots[0] = reinterpret_cast<int32_t*>(buf_sram + o_d0);
        sram_dots[1] = reinterpret_cast<int32_t*>(buf_sram + o_d1);
        sram_k_kv[0] = reinterpret_cast<float*>(buf_sram + o_k0);
        sram_k_kv[1] = reinterpret_cast<float*>(buf_sram + o_k1);
        sram_v_kv[0] = reinterpret_cast<float*>(buf_sram + o_v0);
        sram_v_kv[1] = reinterpret_cast<float*>(buf_sram + o_v1);

        mem.psram_weights = emb_bytes + total_packed + total_f32 * sizeof(float) + 2 * rope_elems * sizeof(float);
        mem.psram_states = (n_gla * gla_elems + n_kv * 2 * kv_elems) * sizeof(float);
        mem.psram_acts = acts_elems * sizeof(float);
        mem.sram_scratch = s_off + sizeof(g_lut8) + sizeof(g_sig_lut);
        return true;
    }

    void reset_states() {
        const int32_t Hd = cfg.head_dim();
        const size_t gla_elems = static_cast<size_t>(cfg.n_heads) * Hd * Hd;
        const size_t kv_elems = static_cast<size_t>(cfg.window_size) * cfg.n_kv_heads * Hd;
        for (float* s : pre_gla) std::fill(s, s + gla_elems, 0.0f);
        for (float* s : coda_gla) std::fill(s, s + gla_elems, 0.0f);
        for (int32_t lp = 0; lp < max_loops_alloc; ++lp) {
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                if (core[i].is_gqa) {
                    std::fill(core_k[lp][i], core_k[lp][i] + kv_elems, 0.0f);
                    std::fill(core_v[lp][i], core_v[lp][i] + kv_elems, 0.0f);
                } else {
                    std::fill(core_gla[lp][i], core_gla[lp][i] + gla_elems, 0.0f);
                }
            }
        }
    }

    template <typename Fn>
    void dispatch(int32_t n_items, Fn&& fn) const {
        if (!par_for || n_items <= 1) {
            fn(0, 1);
            return;
        }
        struct Wrap { Fn* f; };
        Wrap w{&fn};
        par_for(par_ctx, n_items, [](void* ctx, int32_t tid, int32_t nt) {
            (*static_cast<Wrap*>(ctx)->f)(tid, nt);
        }, &w);
    }

    void apply_rope_lut(float* vec, int32_t n_heads, int32_t Hd, int32_t pos) const {
        const int32_t half_hd = Hd / 2;
        const float* cp = rope_cos + static_cast<size_t>(pos) * half_hd;
        const float* sp = rope_sin + static_cast<size_t>(pos) * half_hd;
        for (int32_t h = 0; h < n_heads; ++h) {
            float* v = vec + h * Hd;
            for (int32_t i = 0; i < half_hd; ++i) {
                float c = cp[i], s = sp[i];
                float v0 = v[i * 2], v1 = v[i * 2 + 1];
                v[i * 2]     = v0 * c - v1 * s;
                v[i * 2 + 1] = v0 * s + v1 * c;
            }
        }
    }

    void rms_norm_quant_tile(const float* x_src, const float* norm_w, float* xn_dst,
                             int32_t cur, int32_t in_dim, int32_t in_pad) const {
        dispatch(cur, [&](int32_t tid, int32_t nt) {
            int32_t b0 = (cur * tid) / nt, b1 = (cur * (tid + 1)) / nt;
            for (int32_t b = b0; b < b1; ++b) {
                float* xb = xn_dst + static_cast<size_t>(b) * in_dim;
                bitloop::rms_norm(x_src + static_cast<size_t>(b) * in_dim, norm_w, xb, in_dim, cfg.rms_eps);
                sram_xsc[b] = quantize_i8_s3(xb, in_dim, in_pad,
                                             sram_qx + static_cast<size_t>(b) * in_pad, sram_xs[b]);
            }
        });
    }

    void quantize_tile(const float* src, int32_t cur, int32_t in_dim, int32_t in_pad) const {
        dispatch(cur, [&](int32_t tid, int32_t nt) {
            int32_t b0 = (cur * tid) / nt, b1 = (cur * (tid + 1)) / nt;
            for (int32_t b = b0; b < b1; ++b) {
                sram_xsc[b] = quantize_i8_s3(
                    src + static_cast<size_t>(b) * in_dim, in_dim, in_pad,
                    sram_qx + static_cast<size_t>(b) * in_pad, sram_xs[b]);
            }
        });
    }

    // Expands each weight row ONCE, runs batched IRAM PIE dot over all cur tokens, flushes 8 cols.
    void matmul_1b(const Mat1B& mat, int32_t cur, float* out) const {
        int64_t t0 = now_us();
        const int32_t row_bytes = mat.in_pad >> 3;
        const int32_t in_pad = mat.in_pad;
        const int32_t in_dim = mat.in_dim;
        const int32_t out_dim = mat.out_dim;
        const int32_t n_blocks16 = in_pad >> 4;
        dispatch(out_dim, [&](int32_t tid, int32_t nt) {
            int32_t m0 = (out_dim * tid) / nt;
            int32_t m1 = (out_dim * (tid + 1)) / nt;
            int8_t* wexp = sram_wexp[tid & 1];
            float* ob = sram_out_blk[tid & 1];
            int32_t* dots = sram_dots[tid & 1];
            (void)dots; (void)n_blocks16;
            for (int32_t m8 = m0; m8 < m1; m8 += 8) {
                int32_t nm = std::min(int32_t(8), m1 - m8);
                for (int32_t c = 0; c < nm; ++c) {
                    int32_t m = m8 + c;
                    unpack_row_1b(mat.packed + static_cast<size_t>(m) * row_bytes, in_dim, wexp);
                    const float rs = mat.row_scales[m];
#if defined(BL19_USE_S3_PIE)
                    if (n_blocks16 >= 4 && (n_blocks16 & 3) == 0 && in_dim == in_pad) {
                        s3_dot_i8_batch(wexp, sram_qx, in_pad, n_blocks16, cur, dots);
                        for (int32_t b = 0; b < cur; ++b) {
                            ob[b * 8 + c] = static_cast<float>(dots[b]) * (sram_xsc[b] * rs);
                        }
                        continue;
                    }
#endif
                    for (int32_t b = 0; b < cur; ++b) {
                        int32_t dot = dot_expanded_row(wexp, sram_qx + static_cast<size_t>(b) * in_pad, in_dim);
                        ob[b * 8 + c] = static_cast<float>(dot) * (sram_xsc[b] * rs);
                    }
                }
                for (int32_t b = 0; b < cur; ++b) {
                    std::memcpy(out + static_cast<size_t>(b) * out_dim + m8,
                                ob + b * 8, static_cast<size_t>(nm) * sizeof(float));
                }
            }
        });
        prof.mm_us += now_us() - t0;
    }

    void run_ffn_tile(const Block1B& blk, float* x_tile, int32_t cur, float* out_tmp) const {
        const int32_t D = cfg.d_model, FF = cfg.d_ff;
        rms_norm_quant_tile(x_tile, blk.norm_ffn, act_xn, cur, D, d_pad);
        matmul_1b(blk.w_ff_gate, cur, act_fg);
        matmul_1b(blk.w_ff_up, cur, act_fu);
        dispatch(cur, [&](int32_t tid, int32_t nt) {
            int32_t b0 = (cur * tid) / nt, b1 = (cur * (tid + 1)) / nt;
            for (int32_t b = b0; b < b1; ++b) {
                float* fg = act_fg + static_cast<size_t>(b) * FF;
                const float* fu = act_fu + static_cast<size_t>(b) * FF;
                for (int32_t i = 0; i < FF; ++i) fg[i] = silu_s3(fg[i]) * fu[i];
                sram_xsc[b] = quantize_i8_s3(fg, FF, ff_pad,
                                             sram_qx + static_cast<size_t>(b) * ff_pad, sram_xs[b]);
            }
        });
        matmul_1b(blk.w_ff_down, cur, out_tmp);
        const size_t bD = static_cast<size_t>(cur) * D;
        for (size_t i = 0; i < bD; ++i) x_tile[i] += out_tmp[i];
    }

    void run_gla_block(const Block1B& blk, float* gla_state, float* x_batch, int32_t B) const {
        const int32_t D = cfg.d_model, H = cfg.n_heads, Hd = cfg.head_dim();
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(Hd));
        for (int32_t b0 = 0; b0 < B; b0 += kBatchTile) {
            const int32_t cur = std::min(kBatchTile, B - b0);
            float* xt = x_batch + static_cast<size_t>(b0) * D;
            rms_norm_quant_tile(xt, blk.norm_attn, act_xn, cur, D, d_pad);
            matmul_1b(blk.w_q, cur, act_q);
            matmul_1b(blk.w_k, cur, act_k);
            matmul_1b(blk.w_v, cur, act_v);
            matmul_1b(blk.w_gate_alpha, cur, act_a);

            // Iterate b inside h so each head's 4 KB state matrix stays hot in DCache across the tile.
            int64_t tg = now_us();
            dispatch(H, [&](int32_t tid, int32_t nt) {
                int32_t h0 = (H * tid) / nt, h1 = (H * (tid + 1)) / nt;
                for (int32_t h = h0; h < h1; ++h) {
                    float* S = gla_state + static_cast<size_t>(h) * Hd * Hd;
                    for (int32_t b = 0; b < cur; ++b) {
                        const float* qh = act_q + static_cast<size_t>(b) * D + h * Hd;
                        const float* kh = act_k + static_cast<size_t>(b) * D + h * Hd;
                        const float* vh = act_v + static_cast<size_t>(b) * D + h * Hd;
                        const float* ah = act_a + static_cast<size_t>(b) * D + h * Hd;
                        float* oh = act_xn + static_cast<size_t>(b) * D + h * Hd;
                        for (int32_t i = 0; i < Hd; ++i) {
                            float dec = sigmoid_s3(ah[i]), ki = kh[i];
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
            prof.gla_us += now_us() - tg;

            quantize_tile(act_xn, cur, D, d_pad);
            matmul_1b(blk.w_o, cur, act_q);
            const size_t bD = static_cast<size_t>(cur) * D;
            for (size_t i = 0; i < bD; ++i) xt[i] += act_q[i];
            run_ffn_tile(blk, xt, cur, act_q);
        }
    }

    void gqa_attend_tile(const Block1B& blk, const float* k_cache, const float* v_cache,
                         int32_t b0, int32_t cur, int32_t start_pos,
                         bool do_bidir, int32_t max_pos) const {
        const int32_t D = cfg.d_model, H = cfg.n_heads, Hd = cfg.head_dim();
        const int32_t kv_dim = cfg.n_kv_heads * Hd;
        const int32_t kv_mul = H / cfg.n_kv_heads;
        const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(Hd));
        const int32_t n_kvh = cfg.n_kv_heads;
        const int32_t max_j = do_bidir
            ? std::max(std::min(max_pos, tok::BIDIR_PREFIX_V5 - 1), start_pos + b0 + cur - 1)
            : (start_pos + b0 + cur - 1);
        const int32_t stage_len = std::min(max_j + 1, cfg.window_size);
        int64_t tq = now_us();
        dispatch(n_kvh, [&](int32_t tid, int32_t nt) {
            int32_t k0 = (n_kvh * tid) / nt, k1 = (n_kvh * (tid + 1)) / nt;
            float* scores = sram_scores[tid & 1];
            float* ks = sram_k_kv[tid & 1];
            float* vs = sram_v_kv[tid & 1];
            for (int32_t kvh = k0; kvh < k1; ++kvh) {
                for (int32_t t = 0; t < stage_len; ++t) {
                    std::memcpy(ks + static_cast<size_t>(t) * Hd,
                                k_cache + static_cast<size_t>(t) * kv_dim + kvh * Hd,
                                static_cast<size_t>(Hd) * sizeof(float));
                    std::memcpy(vs + static_cast<size_t>(t) * Hd,
                                v_cache + static_cast<size_t>(t) * kv_dim + kvh * Hd,
                                static_cast<size_t>(Hd) * sizeof(float));
                }
                int32_t h_beg = kvh * kv_mul, h_end = h_beg + kv_mul;
                for (int32_t h = h_beg; h < h_end; ++h) {
                    const float* rb_h = blk.rel_bias ? (blk.rel_bias + h * 225) : nullptr;
                    for (int32_t b = 0; b < cur; ++b) {
                        int32_t pos = start_pos + b0 + b;
                        int32_t j_end = (do_bidir && pos < tok::BIDIR_PREFIX_V5)
                            ? std::min(max_pos, tok::BIDIR_PREFIX_V5 - 1) : pos;
                        int32_t ctx_len = std::min(j_end + 1, cfg.window_size);
                        const float* qh = act_q + static_cast<size_t>(b0 + b) * D + h * Hd;
                        int32_t sq_p = pos - tok::BOARD_OFF_V5;
                        const bool has_rb = (rb_h && sq_p >= 0 && sq_p < 64);
                        const int32_t pr = sq_p >> 3, pc = sq_p & 7;
                        float max_s = -1e30f;
                        for (int32_t t = 0; t < ctx_len; ++t) {
                            const float* kt = ks + static_cast<size_t>(t) * Hd;
                            float dot = 0.0f;
                            for (int32_t i = 0; i < Hd; ++i) dot += qh[i] * kt[i];
                            float s = dot * inv_sqrt_hd;
                            if (has_rb) {
                                int32_t sq_t = t - tok::BOARD_OFF_V5;
                                if (sq_t >= 0 && sq_t < 64) {
                                    int32_t dr = pr - (sq_t >> 3) + 7;
                                    int32_t dc = pc - (sq_t & 7) + 7;
                                    s += rb_h[dr * 15 + dc];
                                }
                            }
                            scores[t] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_exp = 0.0f;
                        for (int32_t t = 0; t < ctx_len; ++t) {
                            float e = fast_exp_s3(scores[t] - max_s);
                            scores[t] = e;
                            sum_exp += e;
                        }
                        float inv_sum = 1.0f / (sum_exp + 1e-9f);
                        float* oh = act_xn + static_cast<size_t>(b) * D + h * Hd;
                        std::fill(oh, oh + Hd, 0.0f);
                        for (int32_t tt = 0; tt < ctx_len; ++tt) {
                            float w = scores[tt] * inv_sum;
                            const float* vt = vs + static_cast<size_t>(tt) * Hd;
                            for (int32_t i = 0; i < Hd; ++i) oh[i] += w * vt[i];
                        }
                    }
                }
            }
        });
        prof.gqa_us += now_us() - tq;
    }

    void run_gqa_block(const Block1B& blk, float* k_cache, float* v_cache,
                       float* x_batch, int32_t B, int32_t start_pos) const {
        const int32_t D = cfg.d_model, H = cfg.n_heads, Hd = cfg.head_dim();
        const int32_t kv_dim = cfg.n_kv_heads * Hd;
        const bool do_bidir = start_pos < tok::BIDIR_PREFIX_V5 && B > 1;
        const int32_t max_pos = start_pos + B - 1;

        for (int32_t b0 = 0; b0 < B; b0 += kBatchTile) {
            const int32_t cur = std::min(kBatchTile, B - b0);
            float* xt = x_batch + static_cast<size_t>(b0) * D;
            rms_norm_quant_tile(xt, blk.norm_attn, act_xn, cur, D, d_pad);
            float* qb = act_q + static_cast<size_t>(b0) * D;
            float* kb = k_cache + static_cast<size_t>(start_pos + b0) * kv_dim;
            float* vb = v_cache + static_cast<size_t>(start_pos + b0) * kv_dim;
            matmul_1b(blk.w_q, cur, qb);
            matmul_1b(blk.w_k, cur, kb);
            matmul_1b(blk.w_v, cur, vb);
            for (int32_t b = 0; b < cur; ++b) {
                int32_t pos = start_pos + b0 + b;
                apply_rope_lut(qb + static_cast<size_t>(b) * D, H, Hd, pos);
                apply_rope_lut(kb + static_cast<size_t>(b) * kv_dim, cfg.n_kv_heads, Hd, pos);
            }
        }
        for (int32_t b0 = 0; b0 < B; b0 += kBatchTile) {
            const int32_t cur = std::min(kBatchTile, B - b0);
            float* xt = x_batch + static_cast<size_t>(b0) * D;
            gqa_attend_tile(blk, k_cache, v_cache, b0, cur, start_pos, do_bidir, max_pos);
            quantize_tile(act_xn, cur, D, d_pad);
            matmul_1b(blk.w_o, cur, act_k);
            const size_t bD = static_cast<size_t>(cur) * D;
            for (size_t i = 0; i < bD; ++i) xt[i] += act_k[i];
            run_ffn_tile(blk, xt, cur, act_k);
        }
    }

    // Runs [0..B-1] tokens (B <= IN_LEN_V5, start_pos + B <= window_size), writes final hidden state.
    bool forward_tokens(const uint16_t* ids, int32_t B, int32_t start_pos, int32_t loops,
                        float* last_h_out, const uint8_t* sq_feat64 = nullptr) const {
        if (B <= 0 || B > b_max || loops <= 0 || loops > max_loops_alloc ||
            start_pos < 0 || start_pos + B > cfg.window_size) return false;
        const int32_t D = cfg.d_model;
        for (int32_t b = 0; b < B; ++b) {
            int32_t tid = ids[b] % cfg.vocab_size;
            float sc = embed_scales[tid];
            const int8_t* src = embed_q8 + static_cast<size_t>(tid) * D;
            float* dst = act_x + static_cast<size_t>(b) * D;
            int32_t abs_pos = start_pos + b;
            if (abs_pos >= tok::BOARD_OFF_V5 && abs_pos < tok::BOARD_OFF_V5 + 64) {
                int32_t sq = abs_pos - tok::BOARD_OFF_V5;
                const float* re = rank_emb + static_cast<size_t>(sq >> 3) * D;
                const float* fe = file_emb + static_cast<size_t>(sq & 7) * D;
                if (sq_feat64) {
                    uint8_t f = sq_feat64[sq];
                    const float* ae = atk_emb + static_cast<size_t>(std::min(4, int(f & 7))) * D;
                    const float* de = def_emb + static_cast<size_t>(std::min(4, int((f >> 3) & 7))) * D;
                    const float* pe = pin_emb + static_cast<size_t>((f >> 6) & 1) * D;
                    const float* ue = undef_emb + static_cast<size_t>((f >> 7) & 1) * D;
                    for (int32_t i = 0; i < D; ++i)
                        dst[i] = static_cast<float>(src[i]) * sc + re[i] + fe[i] + ae[i] + de[i] + pe[i] + ue[i];
                } else {
                    for (int32_t i = 0; i < D; ++i) dst[i] = static_cast<float>(src[i]) * sc + re[i] + fe[i];
                }
            } else {
                for (int32_t i = 0; i < D; ++i) dst[i] = static_cast<float>(src[i]) * sc;
            }
        }

        for (int32_t i = 0; i < cfg.prelude_layers; ++i) {
            run_gla_block(prelude[i], pre_gla[i], act_x, B);
        }
        for (int32_t b0 = 0; b0 < B; b0 += kBatchTile) {
            const int32_t cur = std::min(kBatchTile, B - b0);
            quantize_tile(act_x + static_cast<size_t>(b0) * D, cur, D, d_pad);
            matmul_1b(w_inject, cur, act_inj + static_cast<size_t>(b0) * D);
        }
        const float loop_scale = 1.0f / std::sqrt(static_cast<float>(loops));
        const size_t bD = static_cast<size_t>(B) * D;
        for (int32_t lp = 0; lp < loops; ++lp) {
            for (size_t i = 0; i < bD; ++i) act_x[i] += loop_scale * act_inj[i];
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                if (core[i].is_gqa) run_gqa_block(core[i], core_k[lp][i], core_v[lp][i], act_x, B, start_pos);
                else run_gla_block(core[i], core_gla[lp][i], act_x, B);
            }
        }
        for (int32_t i = 0; i < cfg.coda_layers; ++i) {
            run_gla_block(coda[i], coda_gla[i], act_x, B);
        }
        bitloop::rms_norm(act_x + static_cast<size_t>(B - 1) * D, final_norm, last_h_out, D, cfg.rms_eps);
        return true;
    }

    float eval_p_halt(const float* h) const {
        float z = halt_b;
        for (int32_t i = 0; i < cfg.d_model; ++i) z += halt_w[i] * h[i];
        return bitloop::sigmoid(z);
    }

    float eval_val_head(const float* h) const {
        if (!has_val_head || !val_w) return 0.0f;
        float z = val_b;
        for (int32_t i = 0; i < cfg.d_model; ++i) z += val_w[i] * h[i];
        return std::tanh(z);
    }

    void score_candidates(const float* h, const std::vector<uint16_t>& cands, std::vector<float>& out) const {
        const int32_t D = cfg.d_model;
        int32_t xs = 0;
        float xsc = bitloop::quantize_absmax_i8(h, D, d_pad, sram_qx, xs);
        out.resize(cands.size());
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            uint16_t v = cands[ci];
            const int8_t* row = embed_q8 + static_cast<size_t>(v) * D;
            int32_t dot = 0;
            for (int32_t d = 0; d < D; ++d) dot += static_cast<int32_t>(row[d]) * static_cast<int32_t>(sram_qx[d]);
            out[ci] = static_cast<float>(dot) * (embed_scales[v] * xsc);
        }
    }

    static bool find_mate_in_1(const ChessBoard& board, const std::vector<Move>& legal, Move& out) {
        for (const auto& m : legal) {
            ChessBoard next = board;
            next.make_move(m);
            if (next.in_check(next.white_to_move) && next.generate_legal().empty()) { out = m; return true; }
        }
        return false;
    }

    static bool find_mate_in_2(const ChessBoard& board, const std::vector<Move>& legal, Move& out) {
        Move dummy;
        for (const auto& m1 : legal) {
            ChessBoard b1 = board;
            b1.make_move(m1);
            if (!b1.in_check(b1.white_to_move)) continue;
            auto opp = b1.generate_legal();
            if (opp.empty()) { out = m1; return true; }
            bool all_mate = true;
            for (const auto& m2 : opp) {
                ChessBoard b2 = b1;
                b2.make_move(m2);
                if (!find_mate_in_1(b2, b2.generate_legal(), dummy)) { all_mate = false; break; }
            }
            if (all_mate) { out = m1; return true; }
        }
        return false;
    }

    static std::vector<float> softmax(const std::vector<float>& logits) {
        float mx = -1e30f;
        for (float v : logits) if (v > mx) mx = v;
        std::vector<float> p(logits.size());
        float s = 0.0f;
        for (size_t i = 0; i < logits.size(); ++i) { p[i] = std::exp(logits[i] - mx); s += p[i]; }
        float inv = 1.0f / (s + 1e-12f);
        for (float& v : p) v *= inv;
        return p;
    }

    struct Refute { uint16_t r_tok = tok::EOS, c_tok = tok::SYM_C0; };
    static Refute analyze_refutation(const ChessBoard& board, const Move& mv, float q_best,
                                     const std::vector<uint64_t>& hist) {
        Refute rr;
        const float mat_before = static_cast<float>(board.material_diff_stm());
        ChessBoard nb = board;
        nb.make_move(mv);
        uint64_t nh = nb.zobrist_hash();
        bool is_rep = std::find(hist.begin(), hist.end(), nh) != hist.end();
        auto opp = nb.generate_legal();
        if (opp.empty()) {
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
        Move worst = oc[0].m;
        for (size_t i = 0; i < k; ++i) {
            ChessBoard b2 = nb;
            b2.make_move(oc[i].m);
            float rq = -ChessBoard::qsearch_material(b2, 2, -1e9f, 1e9f);
            if (rq > best_opp_q) { best_opp_q = rq; worst = oc[i].m; }
        }
        rr.r_tok = tok::move_vocab().encode(worst.to_uci());
        if (rr.r_tok == tok::UNK) rr.r_tok = tok::EOS;
        float q_after = -best_opp_q;
        if (is_rep && mat_before >= 1.0f) rr.c_tok = tok::SYM_C3;
        else if ((q_after - mat_before) <= -2.0f || (q_best - q_after) >= 2.0f) rr.c_tok = tok::SYM_C1;
        else {
            auto th = nb.detect_tactical_threat();
            if (th.threat_type_tok == tok::TAC_FORK || th.threat_type_tok == tok::TAC_SKEWER ||
                (q_after - mat_before) <= -1.0f) rr.c_tok = tok::SYM_C2;
            else rr.c_tok = tok::SYM_C0;
        }
        return rr;
    }

    RunResult infer_v5(const ChessBoard& board,
                       const std::array<uint16_t, tok::LAST12_LEN_V5>& last12,
                       int rep_cnt, int elo, double clk_sec, double base_sec,
                       const std::vector<uint64_t>& pos_history,
                       bool enable_tactical_checks,
                       bool fast_0ply = false) {
        RunResult res;
        prof.reset();
        int64_t t_start = now_us();
        auto legal = board.generate_legal();
        if (legal.empty()) return res;

        std::vector<uint16_t> mv_cands;
        mv_cands.reserve(legal.size());
        for (const auto& m : legal) mv_cands.push_back(tok::move_vocab().encode(m.to_uci()));

        uint16_t in96[kPrefillWithD];
        uint8_t feat64[64];
        board.encode_input_v5(tok::elo_to_tok(elo), tok::clk_to_tok(clk_sec, base_sec), rep_cnt, last12, in96, feat64);
        in96[tok::IN_LEN_V5] = tok::SYM_D;

        const int32_t loops = max_loops_alloc;
        std::vector<float> last_h(static_cast<size_t>(cfg.d_model));
        reset_states();
        forward_tokens(in96, kPrefillWithD, 0, loops, last_h.data(), feat64);
        res.loops_used = loops;

        float q_best = -1e9f;
        if (enable_tactical_checks || !fast_0ply) {
            for (const auto& lm : legal) {
                if (lm.promo != 0 && lm.promo != 5) continue;
                ChessBoard nb = board;
                nb.make_move(lm);
                float q = -ChessBoard::qsearch_material(nb, 2, -1e9f, 1e9f);
                if (q > q_best) q_best = q;
            }
        }

        int32_t pos = kPrefillWithD;

        std::unordered_set<uint16_t> tabu;
        std::ostringstream ts;
        ts << "<thinking>";
        if (!fast_0ply) {
            std::vector<float> draft_logits;
            constexpr int kMaxRounds = 3;
            for (int round = 0; round < kMaxRounds; ++round) {
                std::vector<uint16_t> allowed;
                allowed.reserve(mv_cands.size());
                for (uint16_t id : mv_cands) if (tabu.find(id) == tabu.end()) allowed.push_back(id);
                if (allowed.empty()) allowed = mv_cands;
                score_candidates(last_h.data(), allowed, draft_logits);
                size_t bi = 0;
                for (size_t i = 1; i < draft_logits.size(); ++i) if (draft_logits[i] > draft_logits[bi]) bi = i;
                uint16_t d_tok = allowed[bi];
                Move d_mv = legal[0];
                for (size_t i = 0; i < legal.size(); ++i) if (mv_cands[i] == d_tok) { d_mv = legal[i]; break; }

                Refute rr = analyze_refutation(board, d_mv, q_best, pos_history);
                ts << " <D> " << d_mv.to_uci() << " <R> " << tok::token_name(rr.r_tok)
                   << " " << tok::token_name(rr.c_tok);
                if (pos + 4 >= cfg.window_size) break;
                uint16_t t4[4] = {d_tok, tok::SYM_R, rr.r_tok, rr.c_tok};
                forward_tokens(t4, 4, pos, loops, last_h.data());
                pos += 4;
                float p_halt = eval_p_halt(last_h.data());
                bool keep_going = (rr.c_tok != tok::SYM_C0) && (round + 1 < kMaxRounds) && (pos + 3 < cfg.window_size);
                if (rr.c_tok != tok::SYM_C0) tabu.insert(d_tok);
                if (!keep_going && p_halt < 0.5f && round + 1 < kMaxRounds && rr.c_tok != tok::SYM_C0) keep_going = true;
                if (keep_going) {
                    ts << " <L>";
                    uint16_t t2[2] = {tok::SYM_L, tok::SYM_D};
                    forward_tokens(t2, 2, pos, loops, last_h.data());
                    pos += 2;
                } else {
                    ts << " <H>";
                    uint16_t t2[2] = {tok::SYM_H, tok::SYM_M};
                    forward_tokens(t2, 2, pos, loops, last_h.data());
                    pos += 2;
                    break;
                }
            }
        } else {
            ts << " <FAST>";
        }

        std::vector<float> mv_logits;
        score_candidates(last_h.data(), mv_cands, mv_logits);
        if (!tabu.empty() && tabu.size() < mv_cands.size()) {
            for (size_t i = 0; i < mv_cands.size(); ++i) if (tabu.find(mv_cands[i]) != tabu.end()) mv_logits[i] -= 8.0f;
        }
        auto probs = softmax(mv_logits);
        res.ranked.reserve(legal.size());
        for (size_t i = 0; i < legal.size(); ++i) res.ranked.push_back({legal[i], mv_cands[i], probs[i]});
        std::sort(res.ranked.begin(), res.ranked.end(),
                  [](const MoveProb& a, const MoveProb& b) { return a.prob > b.prob; });

        if (fast_0ply) {
            size_t pick = bitloop::select_fast0_move(board, legal, mv_logits, pos_history, res.forced_mate);
            uint16_t ptok = mv_cands[pick];
            for (size_t i = 0; i < res.ranked.size(); ++i) {
                if (res.ranked[i].tok_id == ptok) { std::swap(res.ranked[0], res.ranked[i]); break; }
            }
        } else if (enable_tactical_checks) {
            Move forced;
            if (find_mate_in_1(board, legal, forced) || find_mate_in_2(board, legal, forced)) {
                uint16_t mtok = tok::move_vocab().encode(forced.to_uci());
                for (size_t i = 0; i < res.ranked.size(); ++i) {
                    if (res.ranked[i].tok_id == mtok) { std::swap(res.ranked[0], res.ranked[i]); break; }
                }
                res.forced_mate = true;
            } else {
                size_t pick = bitloop::select_fast0_move(board, legal, mv_logits, pos_history, res.forced_mate);
                uint16_t ptok = mv_cands[pick];
                for (size_t i = 0; i < res.ranked.size(); ++i) {
                    if (res.ranked[i].tok_id == ptok) { std::swap(res.ranked[0], res.ranked[i]); break; }
                }
            }
        }
        ts << " <M> " << res.ranked[0].move.to_uci() << " </thinking>";
        res.thinking = ts.str();
        int64_t total_us = now_us() - t_start;
        prof.other_us = std::max<int64_t>(0, total_us - prof.mm_us - prof.gla_us - prof.gqa_us);
        res.prof = prof;
        return res;
    }
};

} // namespace bl19s3
