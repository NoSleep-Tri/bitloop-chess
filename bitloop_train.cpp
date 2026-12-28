// bitloop_train.cpp — Pure C++17 CPU Trainer for BitLoop-Chess (96-token <thinking> format)
// FP32 Master Weights + BitNet 1.58-bit STE + SubLN + AdamW + Cosine LR + Grad Clip
// Supports epoch shuffling, periodic validation, .bl15t master resume, and best I2 .bl15 export.
//
// Usage:
//   ./bitloop_train <train.bld> <out.bl15> [--val val.bld] [--eval-every N] [--eval-samples M]
//                   [--best-out best.bl15] [--ckpt model.bl15t] [--resume model.bl15t]
//                   [--steps N] [--batch B] [--lr F] [--threads T] [--d-model D] [--seed S]
//   ./bitloop_train --grad-check

#include "bl_lang.hpp"
#include "vk_gemm.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace bitloop;

// ============================================================================
// 1. Parameter & AdamW Helpers
// ============================================================================
struct Param {
    std::vector<float> w, g, m, v, ema_w;
    bool decay = true;

    void init(size_t n, float init_std, std::mt19937& rng, bool weight_decay = true, float const_val = 0.0f) {
        decay = weight_decay;
        w.assign(n, const_val);
        g.assign(n, 0.0f);
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
        ema_w.clear();
        if (init_std > 0.0f) {
            std::normal_distribution<float> nd(0.0f, init_std);
            for (auto& x : w) x = nd(rng);
        }
    }

    void update_ema(float ema_decay) {
        if (ema_w.size() != w.size()) ema_w = w;
        const float one_m = 1.0f - ema_decay;
        const size_t n = w.size();
        for (size_t i = 0; i < n; ++i) ema_w[i] = ema_decay * ema_w[i] + one_m * w[i];
    }

    void zero_grad() { std::fill(g.begin(), g.end(), 0.0f); }
    double grad_sq_sum() const {
        double s = 0.0;
        for (float x : g) s += double(x) * double(x);
        return s;
    }

    void adamw_step(float lr, float b1, float b2, float eps, float wd, float bc1, float bc2, float gscale) {
        const size_t n = w.size();
        const float eff_wd = decay ? wd : 0.0f;
        for (size_t i = 0; i < n; ++i) {
            float gi = g[i] * gscale;
            m[i] = b1 * m[i] + (1.0f - b1) * gi;
            v[i] = b2 * v[i] + (1.0f - b2) * gi * gi;
            float mh = m[i] / bc1;
            float vh = v[i] / bc2;
            w[i] = w[i] * (1.0f - lr * eff_wd) - lr * (mh / (std::sqrt(vh) + eps));
        }
    }
};

struct LinearParam {
    int32_t in_dim = 0, out_dim = 0;
    int vk_w_id = -1;
    Param weight;
    std::vector<float> w_eff_cache;
    const float* shared_w_eff = nullptr;
    bool cache_valid = false;

    void init(int32_t in_d, int32_t out_d, std::mt19937& rng) {
        in_dim = in_d;
        out_dim = out_d;
        weight.init(static_cast<size_t>(out_d) * in_d, 1.0f / std::sqrt(static_cast<float>(in_d)), rng, true);
        cache_valid = false;
    }

    void refresh_cache(bool use_ste) {
        quantize_w(w_eff_cache, use_ste);
        cache_valid = true;
    }

    void invalidate_cache() { cache_valid = false; }

    void quantize_w(std::vector<float>& w_eff, bool use_ste) const {
        if (cache_valid && !w_eff_cache.empty()) {
            w_eff = w_eff_cache;
            return;
        }
        const size_t n = weight.w.size();
        w_eff.resize(n);
        if (!use_ste) { std::memcpy(w_eff.data(), weight.w.data(), n * sizeof(float)); return; }
        double abs_sum = 0.0;
        for (size_t i = 0; i < n; ++i) abs_sum += std::fabs(weight.w[i]);
        float gamma = std::max(1e-6f, static_cast<float>(abs_sum / static_cast<double>(n)));
        float inv = 1.0f / gamma;
        for (size_t i = 0; i < n; ++i) {
            w_eff[i] = std::max(-1.0f, std::min(1.0f, std::nearbyint(weight.w[i] * inv))) * gamma;
        }
    }

    static void quantize_x(const float* x, int32_t T, int32_t in_d, std::vector<float>& x_eff, bool use_ste) {
        x_eff.resize(static_cast<size_t>(T) * in_d);
        if (!use_ste) { std::memcpy(x_eff.data(), x, x_eff.size() * sizeof(float)); return; }
        for (int32_t t = 0; t < T; ++t) {
            const float* src = x + static_cast<size_t>(t) * in_d;
            float* dst = x_eff.data() + static_cast<size_t>(t) * in_d;
            float amax = 0.0f;
            for (int32_t i = 0; i < in_d; ++i) amax = std::max(amax, std::fabs(src[i]));
            if (amax == 0.0f) { std::memset(dst, 0, static_cast<size_t>(in_d) * sizeof(float)); continue; }
            float inv = 127.0f / amax, sc = amax / 127.0f;
            for (int32_t i = 0; i < in_d; ++i) {
                dst[i] = std::max(-127.0f, std::min(127.0f, std::nearbyint(src[i] * inv))) * sc;
            }
        }
    }

    static inline float dot_f32(const float* a, const float* b, int32_t n) {
        int32_t i = 0;
        float acc = 0.0f;
#if BITLOOP_HAS_AVX2
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     v0);
            v1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), v1);
        }
        for (; i + 8 <= n; i += 8) v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v0);
        acc = hsum_ps(_mm256_add_ps(v0, v1));
#endif
        for (; i < n; ++i) acc += a[i] * b[i];
        return acc;
    }

    static inline void axpy_f32(float* dst, const float* src, float alpha, int32_t n) {
        int32_t i = 0;
#if BITLOOP_HAS_AVX2
        const __m256 va = _mm256_set1_ps(alpha);
        for (; i + 8 <= n; i += 8) {
            _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
        }
#endif
        for (; i < n; ++i) dst[i] += alpha * src[i];
    }

    void forward(ThreadPool& pool, const float* x, int32_t T, float* y, bool use_ste) const {
        std::vector<float> tmp_w, x_eff;
        const float* wp = nullptr;
        if (shared_w_eff) {
            wp = shared_w_eff;
        } else if (cache_valid && !w_eff_cache.empty()) {
            wp = w_eff_cache.data();
        } else {
            quantize_w(tmp_w, use_ste);
            wp = tmp_w.data();
        }
        quantize_x(x, T, in_dim, x_eff, use_ste);
        pool.run([&](int tid, int nt) {
            int32_t o0 = (out_dim * tid) / nt, o1 = (out_dim * (tid + 1)) / nt;
            for (int32_t o = o0; o < o1; ++o) {
                const float* wr = wp + static_cast<size_t>(o) * in_dim;
                for (int32_t t = 0; t < T; ++t) {
                    y[static_cast<size_t>(t) * out_dim + o] = dot_f32(x_eff.data() + static_cast<size_t>(t) * in_dim, wr, in_dim);
                }
            }
        });
    }

    void backward(ThreadPool& pool, const float* x, const float* dy, int32_t T, float* dx, bool use_ste) {
        std::vector<float> tmp_w, x_eff;
        const float* wp = nullptr;
        if (shared_w_eff) {
            wp = shared_w_eff;
        } else if (cache_valid && !w_eff_cache.empty()) {
            wp = w_eff_cache.data();
        } else {
            quantize_w(tmp_w, use_ste);
            wp = tmp_w.data();
        }
        quantize_x(x, T, in_dim, x_eff, use_ste);
        pool.run([&](int tid, int nt) {
            int32_t o0 = (out_dim * tid) / nt, o1 = (out_dim * (tid + 1)) / nt;
            for (int32_t o = o0; o < o1; ++o) {
                float* gr = weight.g.data() + static_cast<size_t>(o) * in_dim;
                for (int32_t t = 0; t < T; ++t) {
                    float g = dy[static_cast<size_t>(t) * out_dim + o];
                    if (g != 0.0f) axpy_f32(gr, x_eff.data() + static_cast<size_t>(t) * in_dim, g, in_dim);
                }
            }
        });
        if (dx) {
            pool.run([&](int tid, int nt) {
                int32_t t0 = (T * tid) / nt, t1 = (T * (tid + 1)) / nt;
                for (int32_t t = t0; t < t1; ++t) {
                    float* dxr = dx + static_cast<size_t>(t) * in_dim;
                    const float* dyr = dy + static_cast<size_t>(t) * out_dim;
                    for (int32_t o = 0; o < out_dim; ++o) {
                        float g = dyr[o];
                        if (g != 0.0f) axpy_f32(dxr, wp + static_cast<size_t>(o) * in_dim, g, in_dim);
                    }
                }
            });
        }
    }

    void write_packed(std::ostream& os) const {
        BitLinear bl;
        bl.pack_from_fp32(weight.w.data(), in_dim, out_dim);
        bl.write_bin(os);
    }
};

// ============================================================================
// 2. RMSNorm & RoPE
// ============================================================================
static void rmsnorm_fwd(const float* x, const float* w, float* y, float* inv_rms_out,
                        int32_t T, int32_t D, float eps) {
    for (int32_t t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * D;
        float* yr = y + static_cast<size_t>(t) * D;
        float ss = 0.0f;
        for (int32_t i = 0; i < D; ++i) ss += xr[i] * xr[i];
        float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + eps);
        inv_rms_out[t] = inv;
        for (int32_t i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
    }
}

static void rmsnorm_bwd(const float* x, const float* w, const float* inv_rms,
                        const float* dy, float* dw, float* dx, int32_t T, int32_t D) {
    for (int32_t t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * D;
        const float* dyr = dy + static_cast<size_t>(t) * D;
        float* dxr = dx + static_cast<size_t>(t) * D;
        float inv = inv_rms[t];
        float dot = 0.0f;
        for (int32_t i = 0; i < D; ++i) {
            float xhat = xr[i] * inv;
            dw[i] += dyr[i] * xhat;
            dot += (dyr[i] * w[i]) * xhat;
        }
        float c = dot / static_cast<float>(D);
        for (int32_t i = 0; i < D; ++i) {
            dxr[i] += inv * (dyr[i] * w[i] - (xr[i] * inv) * c);
        }
    }
}

static void apply_rope_dir(float* vec, int32_t n_heads, int32_t Hd, int32_t pos, float theta, float sign) {
    for (int32_t h = 0; h < n_heads; ++h) {
        float* v = vec + h * Hd;
        for (int32_t i = 0; i < Hd; i += 2) {
            float freq = 1.0f / std::pow(theta, static_cast<float>(i) / static_cast<float>(Hd));
            float ang = static_cast<float>(pos) * freq;
            float c = std::cos(ang), s = sign * std::sin(ang);
            float v0 = v[i], v1 = v[i + 1];
            v[i]     = v0 * c - v1 * s;
            v[i + 1] = v0 * s + v1 * c;
        }
    }
}

// ============================================================================
// 3. Trainable Hybrid Block & Cache
// ============================================================================
struct TrainBlock {
    bool is_gqa = false;
    int32_t d_model = 0, d_ff = 0, n_heads = 0, n_kv_heads = 0, head_dim = 0, kv_dim = 0;
    Param norm_attn, norm_ffn;
    LinearParam w_q, w_k, w_v, w_o, w_gate_alpha;
    LinearParam w_ff_gate, w_ff_up, w_ff_down;

    void init(bool gqa, const ModelConfig& cfg, std::mt19937& rng) {
        is_gqa = gqa;
        d_model = cfg.d_model; d_ff = cfg.d_ff;
        n_heads = cfg.n_heads; n_kv_heads = cfg.n_kv_heads;
        head_dim = cfg.head_dim();
        kv_dim = is_gqa ? (n_kv_heads * head_dim) : d_model;
        norm_attn.init(d_model, 0.0f, rng, false, 1.0f);
        norm_ffn.init(d_model, 0.0f, rng, false, 1.0f);
        w_q.init(d_model, d_model, rng);
        w_k.init(d_model, kv_dim, rng);
        w_v.init(d_model, kv_dim, rng);
        w_o.init(d_model, d_model, rng);
        if (!is_gqa) w_gate_alpha.init(d_model, d_model, rng);
        w_ff_gate.init(d_model, d_ff, rng);
        w_ff_up.init(d_model, d_ff, rng);
        w_ff_down.init(d_ff, d_model, rng);
    }

    void collect_params(std::vector<Param*>& out) {
        out.push_back(&norm_attn); out.push_back(&norm_ffn);
        out.push_back(&w_q.weight); out.push_back(&w_k.weight);
        out.push_back(&w_v.weight); out.push_back(&w_o.weight);
        if (!is_gqa) out.push_back(&w_gate_alpha.weight);
        out.push_back(&w_ff_gate.weight); out.push_back(&w_ff_up.weight); out.push_back(&w_ff_down.weight);
    }

    void write_bl15(std::ostream& os) const {
        write_f32_vec(os, norm_attn.w);
        write_f32_vec(os, norm_ffn.w);
        w_q.write_packed(os); w_k.write_packed(os); w_v.write_packed(os); w_o.write_packed(os);
        if (!is_gqa) w_gate_alpha.write_packed(os);
        w_ff_gate.write_packed(os); w_ff_up.write_packed(os); w_ff_down.write_packed(os);
    }
};

struct BlockCache {
    std::vector<float> x_in, xn1, inv_rms1, q, k, v, alpha, q_rope, k_rope, probs, S_hist;
    std::vector<float> attn_out, o_proj, x_mid, xn2, inv_rms2, f_gate, f_up, f_act;
    int32_t pos_offset = 0;
    int32_t prefix_len = 0;
};

static void gla_step_fwd_head(const float* S_prev, float* S_cur,
                              const float* qh, const float* kh, const float* vh, const float* ah,
                              float* oh, int32_t Hd, float inv_sqrt_hd) {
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
            const float* sp = S_prev + i * 64;
            float* sc = S_cur + i * 64;
            __m256 s0 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sp + 0),  _mm256_mul_ps(ki, v0));
            __m256 s1 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sp + 8),  _mm256_mul_ps(ki, v1));
            __m256 s2 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sp + 16), _mm256_mul_ps(ki, v2));
            __m256 s3 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sp + 24), _mm256_mul_ps(ki, v3));
            __m256 s4 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sp + 32), _mm256_mul_ps(ki, v4));
            __m256 s5 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sp + 40), _mm256_mul_ps(ki, v5));
            __m256 s6 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sp + 48), _mm256_mul_ps(ki, v6));
            __m256 s7 = _mm256_fmadd_ps(dec, _mm256_loadu_ps(sp + 56), _mm256_mul_ps(ki, v7));
            _mm256_storeu_ps(sc + 0,  s0); _mm256_storeu_ps(sc + 8,  s1);
            _mm256_storeu_ps(sc + 16, s2); _mm256_storeu_ps(sc + 24, s3);
            _mm256_storeu_ps(sc + 32, s4); _mm256_storeu_ps(sc + 40, s5);
            _mm256_storeu_ps(sc + 48, s6); _mm256_storeu_ps(sc + 56, s7);
            o0 = _mm256_fmadd_ps(qi, s0, o0); o1 = _mm256_fmadd_ps(qi, s1, o1);
            o2 = _mm256_fmadd_ps(qi, s2, o2); o3 = _mm256_fmadd_ps(qi, s3, o3);
            o4 = _mm256_fmadd_ps(qi, s4, o4); o5 = _mm256_fmadd_ps(qi, s5, o5);
            o6 = _mm256_fmadd_ps(qi, s6, o6); o7 = _mm256_fmadd_ps(qi, s7, o7);
        }
        const __m256 scv = _mm256_set1_ps(inv_sqrt_hd);
        _mm256_storeu_ps(oh + 0,  _mm256_mul_ps(o0, scv)); _mm256_storeu_ps(oh + 8,  _mm256_mul_ps(o1, scv));
        _mm256_storeu_ps(oh + 16, _mm256_mul_ps(o2, scv)); _mm256_storeu_ps(oh + 24, _mm256_mul_ps(o3, scv));
        _mm256_storeu_ps(oh + 32, _mm256_mul_ps(o4, scv)); _mm256_storeu_ps(oh + 40, _mm256_mul_ps(o5, scv));
        _mm256_storeu_ps(oh + 48, _mm256_mul_ps(o6, scv)); _mm256_storeu_ps(oh + 56, _mm256_mul_ps(o7, scv));
        return;
    }
#endif
    std::fill(oh, oh + Hd, 0.0f);
    for (int32_t i = 0; i < Hd; ++i) {
        float dec = sigmoid(ah[i]), ki = kh[i], qi = qh[i];
        const float* sp = S_prev + i * Hd;
        float* sc = S_cur + i * Hd;
        for (int32_t j = 0; j < Hd; ++j) {
            float val = dec * sp[j] + ki * vh[j];
            sc[j] = val;
            oh[j] += qi * val;
        }
    }
    for (int32_t j = 0; j < Hd; ++j) oh[j] *= inv_sqrt_hd;
}

static void gla_step_bwd_head(const float* S_prev, const float* S_cur, float* dS,
                              const float* qh, const float* kh, const float* vh, const float* ah,
                              const float* doh, float* dqh, float* dkh, float* dvh, float* dah,
                              int32_t Hd, float inv_sqrt_hd) {
#if BITLOOP_HAS_AVX2
    if (Hd == 64) {
        const __m256 scv = _mm256_set1_ps(inv_sqrt_hd);
        const __m256 v0 = _mm256_loadu_ps(vh + 0),  v1 = _mm256_loadu_ps(vh + 8);
        const __m256 v2 = _mm256_loadu_ps(vh + 16), v3 = _mm256_loadu_ps(vh + 24);
        const __m256 v4 = _mm256_loadu_ps(vh + 32), v5 = _mm256_loadu_ps(vh + 40);
        const __m256 v6 = _mm256_loadu_ps(vh + 48), v7 = _mm256_loadu_ps(vh + 56);
        const __m256 g0 = _mm256_mul_ps(_mm256_loadu_ps(doh + 0),  scv);
        const __m256 g1 = _mm256_mul_ps(_mm256_loadu_ps(doh + 8),  scv);
        const __m256 g2 = _mm256_mul_ps(_mm256_loadu_ps(doh + 16), scv);
        const __m256 g3 = _mm256_mul_ps(_mm256_loadu_ps(doh + 24), scv);
        const __m256 g4 = _mm256_mul_ps(_mm256_loadu_ps(doh + 32), scv);
        const __m256 g5 = _mm256_mul_ps(_mm256_loadu_ps(doh + 40), scv);
        const __m256 g6 = _mm256_mul_ps(_mm256_loadu_ps(doh + 48), scv);
        const __m256 g7 = _mm256_mul_ps(_mm256_loadu_ps(doh + 56), scv);
        __m256 dv0 = _mm256_loadu_ps(dvh + 0),  dv1 = _mm256_loadu_ps(dvh + 8);
        __m256 dv2 = _mm256_loadu_ps(dvh + 16), dv3 = _mm256_loadu_ps(dvh + 24);
        __m256 dv4 = _mm256_loadu_ps(dvh + 32), dv5 = _mm256_loadu_ps(dvh + 40);
        __m256 dv6 = _mm256_loadu_ps(dvh + 48), dv7 = _mm256_loadu_ps(dvh + 56);
        for (int32_t i = 0; i < 64; ++i) {
            float qi = qh[i], dec = sigmoid(ah[i]), ki = kh[i];
            const __m256 qiv = _mm256_set1_ps(qi);
            const __m256 kiv = _mm256_set1_ps(ki);
            const __m256 decv = _mm256_set1_ps(dec);
            float* ds_row = dS + i * 64;
            const float* sc_row = S_cur + i * 64;
            const float* sp_row = S_prev + i * 64;
            __m256 dq_acc = _mm256_setzero_ps(), dk_acc = _mm256_setzero_ps(), dd_acc = _mm256_setzero_ps();
            auto do_lane = [&](int off, __m256 gv, __m256 vv, __m256& dvv) {
                __m256 sc_l = _mm256_loadu_ps(sc_row + off);
                __m256 sp_l = _mm256_loadu_ps(sp_row + off);
                __m256 ds_l = _mm256_fmadd_ps(qiv, gv, _mm256_loadu_ps(ds_row + off));
                dq_acc = _mm256_fmadd_ps(sc_l, gv, dq_acc);
                dk_acc = _mm256_fmadd_ps(ds_l, vv, dk_acc);
                dvv    = _mm256_fmadd_ps(ds_l, kiv, dvv);
                dd_acc = _mm256_fmadd_ps(ds_l, sp_l, dd_acc);
                _mm256_storeu_ps(ds_row + off, _mm256_mul_ps(ds_l, decv));
            };
            do_lane(0,  g0, v0, dv0); do_lane(8,  g1, v1, dv1);
            do_lane(16, g2, v2, dv2); do_lane(24, g3, v3, dv3);
            do_lane(32, g4, v4, dv4); do_lane(40, g5, v5, dv5);
            do_lane(48, g6, v6, dv6); do_lane(56, g7, v7, dv7);
            dqh[i] = hsum_ps(dq_acc);
            dkh[i] = hsum_ps(dk_acc);
            dah[i] = hsum_ps(dd_acc) * dec * (1.0f - dec);
        }
        _mm256_storeu_ps(dvh + 0,  dv0); _mm256_storeu_ps(dvh + 8,  dv1);
        _mm256_storeu_ps(dvh + 16, dv2); _mm256_storeu_ps(dvh + 24, dv3);
        _mm256_storeu_ps(dvh + 32, dv4); _mm256_storeu_ps(dvh + 40, dv5);
        _mm256_storeu_ps(dvh + 48, dv6); _mm256_storeu_ps(dvh + 56, dv7);
        return;
    }
#endif
    for (int32_t i = 0; i < Hd; ++i) {
        float qi = qh[i], dec = sigmoid(ah[i]), ki = kh[i];
        float sum_dq = 0.0f, sum_dk = 0.0f, sum_dd = 0.0f;
        float* ds_row = dS + i * Hd;
        const float* sc_row = S_cur + i * Hd;
        const float* sp_row = S_prev + i * Hd;
        for (int32_t j = 0; j < Hd; ++j) {
            float go = doh[j] * inv_sqrt_hd;
            sum_dq += sc_row[j] * go;
            float dsv = ds_row[j] + qi * go;
            sum_dk += dsv * vh[j];
            dvh[j] += dsv * ki;
            sum_dd += dsv * sp_row[j];
            ds_row[j] = dsv * dec;
        }
        dqh[i] = sum_dq; dkh[i] = sum_dk;
        dah[i] = sum_dd * dec * (1.0f - dec);
    }
}

static void block_fwd(ThreadPool& pool, const TrainBlock& blk, const ModelConfig& cfg,
                      const float* x_in, int32_t T, int32_t pos_offset,
                      const float* S_init, const float* k_prefix, const float* v_prefix, int32_t prefix_len,
                      float* x_out, BlockCache& c, bool use_ste, int32_t bidir_prefix = 0) {
    const int32_t D = blk.d_model, H = blk.n_heads, Hd = blk.head_dim, kv_dim = blk.kv_dim, F = blk.d_ff;
    c.pos_offset = pos_offset;
    c.prefix_len = prefix_len;
    c.x_in.assign(x_in, x_in + static_cast<size_t>(T) * D);
    c.xn1.resize(static_cast<size_t>(T) * D);
    c.inv_rms1.resize(T);
    rmsnorm_fwd(c.x_in.data(), blk.norm_attn.w.data(), c.xn1.data(), c.inv_rms1.data(), T, D, cfg.rms_eps);

    c.q.resize(static_cast<size_t>(T) * D);
    c.k.resize(static_cast<size_t>(T) * kv_dim);
    c.v.resize(static_cast<size_t>(T) * kv_dim);
    blk.w_q.forward(pool, c.xn1.data(), T, c.q.data(), use_ste);
    blk.w_k.forward(pool, c.xn1.data(), T, c.k.data(), use_ste);
    blk.w_v.forward(pool, c.xn1.data(), T, c.v.data(), use_ste);

    c.attn_out.assign(static_cast<size_t>(T) * D, 0.0f);
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(Hd));

    if (!blk.is_gqa) {
        c.alpha.resize(static_cast<size_t>(T) * D);
        blk.w_gate_alpha.forward(pool, c.xn1.data(), T, c.alpha.data(), use_ste);
        const size_t hd2 = static_cast<size_t>(Hd) * Hd;
        c.S_hist.resize(static_cast<size_t>(T + 1) * H * hd2);
        if (S_init) std::memcpy(c.S_hist.data(), S_init, static_cast<size_t>(H) * hd2 * sizeof(float));
        else std::memset(c.S_hist.data(), 0, static_cast<size_t>(H) * hd2 * sizeof(float));
        pool.run([&](int tid, int nt) {
            int32_t h0 = (H * tid) / nt, h1 = (H * (tid + 1)) / nt;
            for (int32_t h = h0; h < h1; ++h) {
                for (int32_t t = 0; t < T; ++t) {
                    const float* S_prev = c.S_hist.data() + (static_cast<size_t>(t) * H + h) * hd2;
                    float* S_cur = c.S_hist.data() + (static_cast<size_t>(t + 1) * H + h) * hd2;
                    gla_step_fwd_head(S_prev, S_cur,
                                      c.q.data() + t * D + h * Hd,
                                      c.k.data() + t * D + h * Hd,
                                      c.v.data() + t * D + h * Hd,
                                      c.alpha.data() + t * D + h * Hd,
                                      c.attn_out.data() + t * D + h * Hd,
                                      Hd, inv_sqrt_hd);
                }
            }
        });
    } else {
        c.q_rope = c.q;
        c.k_rope = c.k;
        for (int32_t t = 0; t < T; ++t) {
            apply_rope_dir(c.q_rope.data() + t * D, H, Hd, pos_offset + t, cfg.rope_theta, 1.0f);
            apply_rope_dir(c.k_rope.data() + t * kv_dim, blk.n_kv_heads, Hd, pos_offset + t, cfg.rope_theta, 1.0f);
        }
        const int32_t kv_mul = H / blk.n_kv_heads;
        const int32_t W = prefix_len + T;
        c.probs.assign(static_cast<size_t>(T) * H * W, 0.0f);
        pool.run([&](int tid, int nt) {
            int32_t h0 = (H * tid) / nt, h1 = (H * (tid + 1)) / nt;
            std::vector<float> scores(W);
            for (int32_t h = h0; h < h1; ++h) {
                int32_t kvh = h / kv_mul;
                for (int32_t t = 0; t < T; ++t) {
                    int32_t abs_t = prefix_len + t;
                    int32_t j_end = (bidir_prefix > 0 && abs_t < bidir_prefix)
                                        ? std::min(W - 1, bidir_prefix - 1) : abs_t;
                    int32_t j0 = std::max(0, j_end - cfg.window_size + 1);
                    const float* qh = c.q_rope.data() + t * D + h * Hd;
                    float max_s = -1e30f;
                    for (int32_t j = j0; j <= j_end; ++j) {
                        const float* kj = (j < prefix_len)
                                              ? (k_prefix + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                              : (c.k_rope.data() + static_cast<size_t>(j - prefix_len) * kv_dim + kvh * Hd);
                        float s = LinearParam::dot_f32(qh, kj, Hd) * inv_sqrt_hd;
                        scores[j] = s;
                        if (s > max_s) max_s = s;
                    }
                    float sum_e = 0.0f;
                    for (int32_t j = j0; j <= j_end; ++j) {
                        float e = fast_exp_scalar(scores[j] - max_s);
                        scores[j] = e; sum_e += e;
                    }
                    float inv_e = 1.0f / (sum_e + 1e-9f);
                    float* pr = c.probs.data() + (static_cast<size_t>(t) * H + h) * W;
                    float* oh = c.attn_out.data() + t * D + h * Hd;
                    for (int32_t j = j0; j <= j_end; ++j) {
                        float p = scores[j] * inv_e;
                        pr[j] = p;
                        const float* vj = (j < prefix_len)
                                              ? (v_prefix + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                              : (c.v.data() + static_cast<size_t>(j - prefix_len) * kv_dim + kvh * Hd);
                        LinearParam::axpy_f32(oh, vj, p, Hd);
                    }
                }
            }
        });
    }

    c.o_proj.resize(static_cast<size_t>(T) * D);
    blk.w_o.forward(pool, c.attn_out.data(), T, c.o_proj.data(), use_ste);
    c.x_mid.resize(static_cast<size_t>(T) * D);
    for (size_t i = 0; i < c.x_mid.size(); ++i) c.x_mid[i] = c.x_in[i] + c.o_proj[i];

    c.xn2.resize(static_cast<size_t>(T) * D);
    c.inv_rms2.resize(T);
    rmsnorm_fwd(c.x_mid.data(), blk.norm_ffn.w.data(), c.xn2.data(), c.inv_rms2.data(), T, D, cfg.rms_eps);

    c.f_gate.resize(static_cast<size_t>(T) * F);
    c.f_up.resize(static_cast<size_t>(T) * F);
    blk.w_ff_gate.forward(pool, c.xn2.data(), T, c.f_gate.data(), use_ste);
    blk.w_ff_up.forward(pool, c.xn2.data(), T, c.f_up.data(), use_ste);
    c.f_act.resize(static_cast<size_t>(T) * F);
    for (size_t i = 0; i < c.f_act.size(); ++i) c.f_act[i] = silu(c.f_gate[i]) * c.f_up[i];

    std::vector<float> down(static_cast<size_t>(T) * D);
    blk.w_ff_down.forward(pool, c.f_act.data(), T, down.data(), use_ste);
    for (size_t i = 0; i < down.size(); ++i) x_out[i] = c.x_mid[i] + down[i];
}

static void block_bwd(ThreadPool& pool, TrainBlock& blk, const ModelConfig& cfg,
                      const BlockCache& c, const float* dy_out, int32_t T,
                      const float* dS_final, float* dS_init_out,
                      const float* k_prefix, const float* v_prefix,
                      float* dk_prefix_out, float* dv_prefix_out,
                      const float* dk_extra, const float* dv_extra,
                      float* dx_in, bool use_ste, int32_t bidir_prefix = 0) {
    const int32_t D = blk.d_model, H = blk.n_heads, Hd = blk.head_dim, kv_dim = blk.kv_dim, F = blk.d_ff;
    const size_t TD = static_cast<size_t>(T) * D;
    const size_t TF = static_cast<size_t>(T) * F;

    std::vector<float> dx_mid(dy_out, dy_out + TD);
    std::vector<float> d_fact(TF, 0.0f);
    blk.w_ff_down.backward(pool, c.f_act.data(), dy_out, T, d_fact.data(), use_ste);
    std::vector<float> d_fgate(TF), d_fup(TF);
    for (size_t i = 0; i < TF; ++i) {
        float g = c.f_gate[i], u = c.f_up[i], s = sigmoid(g);
        d_fup[i] = d_fact[i] * (g * s);
        d_fgate[i] = d_fact[i] * u * s * (1.0f + g * (1.0f - s));
    }
    std::vector<float> d_xn2(TD, 0.0f);
    blk.w_ff_gate.backward(pool, c.xn2.data(), d_fgate.data(), T, d_xn2.data(), use_ste);
    blk.w_ff_up.backward(pool, c.xn2.data(), d_fup.data(), T, d_xn2.data(), use_ste);
    rmsnorm_bwd(c.x_mid.data(), blk.norm_ffn.w.data(), c.inv_rms2.data(), d_xn2.data(),
                blk.norm_ffn.g.data(), dx_mid.data(), T, D);

    std::vector<float> d_attn(TD, 0.0f);
    blk.w_o.backward(pool, c.attn_out.data(), dx_mid.data(), T, d_attn.data(), use_ste);

    std::vector<float> dq(TD, 0.0f), dk(static_cast<size_t>(T) * kv_dim, 0.0f), dv(static_cast<size_t>(T) * kv_dim, 0.0f);
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(Hd));

    if (!blk.is_gqa) {
        std::vector<float> dalpha(TD, 0.0f);
        const size_t hd2 = static_cast<size_t>(Hd) * Hd;
        pool.run([&](int tid, int nt) {
            int32_t h0 = (H * tid) / nt, h1 = (H * (tid + 1)) / nt;
            std::vector<float> dS(hd2, 0.0f);
            for (int32_t h = h0; h < h1; ++h) {
                if (dS_final) std::memcpy(dS.data(), dS_final + static_cast<size_t>(h) * hd2, hd2 * sizeof(float));
                else std::fill(dS.begin(), dS.end(), 0.0f);
                for (int32_t t = T - 1; t >= 0; --t) {
                    const float* S_prev = c.S_hist.data() + (static_cast<size_t>(t) * H + h) * hd2;
                    const float* S_cur  = c.S_hist.data() + (static_cast<size_t>(t + 1) * H + h) * hd2;
                    const float* qh = c.q.data() + t * D + h * Hd;
                    const float* kh = c.k.data() + t * D + h * Hd;
                    const float* vh = c.v.data() + t * D + h * Hd;
                    const float* ah = c.alpha.data() + t * D + h * Hd;
                    const float* doh = d_attn.data() + t * D + h * Hd;
                    float* dqh = dq.data() + t * D + h * Hd;
                    float* dkh = dk.data() + t * D + h * Hd;
                    float* dvh = dv.data() + t * D + h * Hd;
                    float* dah = dalpha.data() + t * D + h * Hd;
                    gla_step_bwd_head(S_prev, S_cur, dS.data(),
                                      qh, kh, vh, ah, doh, dqh, dkh, dvh, dah, Hd, inv_sqrt_hd);
                }
                if (dS_init_out) {
                    LinearParam::axpy_f32(dS_init_out + static_cast<size_t>(h) * hd2, dS.data(), 1.0f, static_cast<int32_t>(hd2));
                }
            }
        });
        std::vector<float> d_xn1(TD, 0.0f);
        blk.w_q.backward(pool, c.xn1.data(), dq.data(), T, d_xn1.data(), use_ste);
        blk.w_k.backward(pool, c.xn1.data(), dk.data(), T, d_xn1.data(), use_ste);
        blk.w_v.backward(pool, c.xn1.data(), dv.data(), T, d_xn1.data(), use_ste);
        blk.w_gate_alpha.backward(pool, c.xn1.data(), dalpha.data(), T, d_xn1.data(), use_ste);
        std::memcpy(dx_in, dx_mid.data(), TD * sizeof(float));
        rmsnorm_bwd(c.x_in.data(), blk.norm_attn.w.data(), c.inv_rms1.data(), d_xn1.data(),
                    blk.norm_attn.g.data(), dx_in, T, D);
    } else {
        const int32_t kv_mul = H / blk.n_kv_heads;
        const int32_t prefix_len = c.prefix_len;
        const int32_t W = prefix_len + T;
        std::vector<float> dq_rope(TD, 0.0f);
        std::vector<float> dk_rope_per_kvh(static_cast<size_t>(blk.n_kv_heads) * T * Hd, 0.0f);
        std::vector<float> dv_per_kvh(static_cast<size_t>(blk.n_kv_heads) * T * Hd, 0.0f);
        pool.run([&](int tid, int nt) {
            int32_t kvh0 = (blk.n_kv_heads * tid) / nt, kvh1 = (blk.n_kv_heads * (tid + 1)) / nt;
            std::vector<float> dp(W);
            for (int32_t kvh = kvh0; kvh < kvh1; ++kvh) {
                float* dkr = dk_rope_per_kvh.data() + static_cast<size_t>(kvh) * T * Hd;
                float* dvr = dv_per_kvh.data() + static_cast<size_t>(kvh) * T * Hd;
                for (int32_t g = 0; g < kv_mul; ++g) {
                    int32_t h = kvh * kv_mul + g;
                    for (int32_t t = 0; t < T; ++t) {
                        int32_t abs_t = prefix_len + t;
                        int32_t j_end = (bidir_prefix > 0 && abs_t < bidir_prefix)
                                            ? std::min(W - 1, bidir_prefix - 1) : abs_t;
                        int32_t j0 = std::max(0, j_end - cfg.window_size + 1);
                        const float* pr = c.probs.data() + (static_cast<size_t>(t) * H + h) * W;
                        const float* doh = d_attn.data() + t * D + h * Hd;
                        float dot_p_dp = 0.0f;
                        for (int32_t j = j0; j <= j_end; ++j) {
                            const float* vj = (j < prefix_len)
                                                  ? (v_prefix + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                                  : (c.v.data() + static_cast<size_t>(j - prefix_len) * kv_dim + kvh * Hd);
                            float* dvj = (j < prefix_len)
                                             ? (dv_prefix_out + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                             : (dvr + (j - prefix_len) * Hd);
                            LinearParam::axpy_f32(dvj, doh, pr[j], Hd);
                            float d = LinearParam::dot_f32(doh, vj, Hd);
                            dp[j] = d; dot_p_dp += pr[j] * d;
                        }
                        const float* qh = c.q_rope.data() + t * D + h * Hd;
                        float* dqh = dq_rope.data() + t * D + h * Hd;
                        for (int32_t j = j0; j <= j_end; ++j) {
                            float ds = pr[j] * (dp[j] - dot_p_dp) * inv_sqrt_hd;
                            const float* kj = (j < prefix_len)
                                                  ? (k_prefix + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                                  : (c.k_rope.data() + static_cast<size_t>(j - prefix_len) * kv_dim + kvh * Hd);
                            float* dkj = (j < prefix_len)
                                             ? (dk_prefix_out + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                             : (dkr + (j - prefix_len) * Hd);
                            LinearParam::axpy_f32(dqh, kj, ds, Hd);
                            LinearParam::axpy_f32(dkj, qh, ds, Hd);
                        }
                    }
                }
            }
        });
        for (int32_t kvh = 0; kvh < blk.n_kv_heads; ++kvh) {
            const float* dkr = dk_rope_per_kvh.data() + static_cast<size_t>(kvh) * T * Hd;
            const float* dvr = dv_per_kvh.data() + static_cast<size_t>(kvh) * T * Hd;
            for (int32_t t = 0; t < T; ++t) {
                std::memcpy(dk.data() + t * kv_dim + kvh * Hd, dkr + t * Hd, Hd * sizeof(float));
                std::memcpy(dv.data() + t * kv_dim + kvh * Hd, dvr + t * Hd, Hd * sizeof(float));
            }
        }
        if (dk_extra) LinearParam::axpy_f32(dk.data(), dk_extra, 1.0f, static_cast<int32_t>(static_cast<size_t>(T) * kv_dim));
        if (dv_extra) LinearParam::axpy_f32(dv.data(), dv_extra, 1.0f, static_cast<int32_t>(static_cast<size_t>(T) * kv_dim));
        dq = dq_rope;
        for (int32_t t = 0; t < T; ++t) {
            apply_rope_dir(dq.data() + t * D, H, Hd, c.pos_offset + t, cfg.rope_theta, -1.0f);
            apply_rope_dir(dk.data() + t * kv_dim, blk.n_kv_heads, Hd, c.pos_offset + t, cfg.rope_theta, -1.0f);
        }
        std::vector<float> d_xn1(TD, 0.0f);
        blk.w_q.backward(pool, c.xn1.data(), dq.data(), T, d_xn1.data(), use_ste);
        blk.w_k.backward(pool, c.xn1.data(), dk.data(), T, d_xn1.data(), use_ste);
        blk.w_v.backward(pool, c.xn1.data(), dv.data(), T, d_xn1.data(), use_ste);
        std::memcpy(dx_in, dx_mid.data(), TD * sizeof(float));
        rmsnorm_bwd(c.x_in.data(), blk.norm_attn.w.data(), c.inv_rms1.data(), d_xn1.data(),
                    blk.norm_attn.g.data(), dx_in, T, D);
    }
}

// ============================================================================
// 4. Full Trainable Model + Eval + .bl15 / .bl15t Checkpointing
// ============================================================================
struct EvalMetrics {
    double val_loss = 0.0;
    double ar_m1_top1 = 0.0;
    double ar_m1_top3 = 0.0;
    double ar_threat_acc = 0.0;
    double ar_t_bin_acc = 0.0;
    double ar_e600_m1 = 0.0;
    double ar_e2500_m1 = 0.0;
    double m2_top1 = 0.0;
    size_t n_loss = 0;
    size_t n_ar = 0;
    size_t n_m2 = 0;
    size_t n_e600 = 0;
    size_t n_e2500 = 0;
};

// Phase-9 loss weights: 2.5x on self-generated <PV> m1, 1.0x on c2 & <PV> m2, 0.5x on c1 & <MOVE> m1.
static inline float token_loss_weight(int32_t tgt, int32_t move_tgt_idx) {
    if (tgt == tok::M1_PV_TGT) return 2.5f;
    if (tgt == tok::CAND1_TGT_IDX || tgt == move_tgt_idx) return 0.5f;
    return 1.0f;
}

static inline bool is_move_target_idx(int32_t tgt, int32_t move_tgt_idx) {
    return tgt == tok::CAND1_TGT_IDX || tgt == tok::CAND2_TGT_IDX ||
           (tgt >= tok::M1_PV_TGT && tgt <= tok::M1_PV_TGT + 3) || tgt == move_tgt_idx;
}

static inline bool is_root_move_target_idx(int32_t tgt, int32_t move_tgt_idx) {
    return tgt == tok::CAND1_TGT_IDX || tgt == tok::CAND2_TGT_IDX ||
           tgt == tok::M1_PV_TGT || tgt == move_tgt_idx;
}

static std::vector<uint16_t> extract_legal_ids(const uint16_t* tokens) {
    ChessBoard board;
    board.from_input_tokens(tokens);
    auto legal = board.generate_legal();
    std::vector<uint16_t> ids;
    ids.reserve(legal.size());
    for (const auto& m : legal) {
        uint16_t id = tok::move_vocab().encode(m.to_uci());
        if (id != tok::UNK) ids.push_back(id);
    }
    return ids;
}

struct TrainModel {
    ModelConfig cfg;
    bool is_gen2 = true;
    Param embed, rank_emb, file_emb;
    std::vector<TrainBlock> prelude, core, coda;
    LinearParam w_inject;
    Param final_norm;
    std::vector<LinearParam> mtp_adapters;

    void init(const ModelConfig& c, uint32_t seed = 42, bool gen2 = true) {
        cfg = c;
        is_gen2 = gen2;
        std::mt19937 rng(seed);
        embed.init(static_cast<size_t>(cfg.vocab_size) * cfg.d_model,
                   1.0f / std::sqrt(static_cast<float>(cfg.d_model)), rng, true);
        rank_emb.init(static_cast<size_t>(8) * cfg.d_model, is_gen2 ? 0.02f : 0.0f, rng, false);
        file_emb.init(static_cast<size_t>(8) * cfg.d_model, is_gen2 ? 0.02f : 0.0f, rng, false);
        prelude.resize(cfg.prelude_layers);
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) prelude[i].init(false, cfg, rng);
        core.resize(cfg.core_layers);
        for (int32_t i = 0; i < cfg.core_layers; ++i) core[i].init(cfg.is_gqa_layer(i), cfg, rng);
        coda.resize(cfg.coda_layers);
        for (int32_t i = 0; i < cfg.coda_layers; ++i) coda[i].init(false, cfg, rng);
        w_inject.init(cfg.d_model, cfg.d_model, rng);
        final_norm.init(cfg.d_model, 0.0f, rng, false, 1.0f);
        mtp_adapters.resize(cfg.mtp_heads);
        for (int32_t m = 0; m < cfg.mtp_heads; ++m) mtp_adapters[m].init(cfg.d_model, cfg.d_model, rng);
    }

    std::vector<LinearParam*> all_linears() {
        std::vector<LinearParam*> ls;
        auto add_blk = [&](TrainBlock& b) {
            ls.push_back(&b.w_q); ls.push_back(&b.w_k); ls.push_back(&b.w_v); ls.push_back(&b.w_o);
            if (!b.is_gqa) ls.push_back(&b.w_gate_alpha);
            ls.push_back(&b.w_ff_gate); ls.push_back(&b.w_ff_up); ls.push_back(&b.w_ff_down);
        };
        for (auto& b : prelude) add_blk(b);
        for (auto& b : core) add_blk(b);
        for (auto& b : coda) add_blk(b);
        ls.push_back(&w_inject);
        for (auto& m : mtp_adapters) ls.push_back(&m);
        return ls;
    }

    void refresh_linear_caches(bool use_ste) {
        for (auto* lp : all_linears()) { lp->cache_valid = false; lp->refresh_cache(use_ste); }
    }

    void upload_vk_weights(VkGemm& vk) {
        for (auto* lp : all_linears()) {
            lp->vk_w_id = vk.upload_weight(lp->vk_w_id, lp->w_eff_cache.data(), lp->w_eff_cache.size());
        }
    }

    void init_ema() {
        for (auto* p : all_params()) p->ema_w = p->w;
    }

    void swap_ema() {
        for (auto* p : all_params()) p->w.swap(p->ema_w);
    }

    std::vector<Param*> all_params() {
        std::vector<Param*> ps;
        ps.push_back(&embed);
        if (is_gen2) { ps.push_back(&rank_emb); ps.push_back(&file_emb); }
        for (auto& b : prelude) b.collect_params(ps);
        for (auto& b : core) b.collect_params(ps);
        for (auto& b : coda) b.collect_params(ps);
        ps.push_back(&w_inject.weight);
        ps.push_back(&final_norm);
        for (auto& m : mtp_adapters) ps.push_back(&m.weight);
        return ps;
    }

    // Legal-move masked CE (fallback to full vocab if target not in legal_ids to prevent NaN).
    float ce_loss_and_grad_masked(ThreadPool& pool, const float* h, uint16_t target,
                                  const std::vector<uint16_t>& legal_ids, float weight,
                                  float* d_h, float label_smooth = 0.0f) {
        if (target == tok::PAD || target >= cfg.vocab_size || weight == 0.0f) return 0.0f;
        int32_t tgt_pos = -1;
        for (size_t i = 0; i < legal_ids.size(); ++i) {
            if (legal_ids[i] == target) { tgt_pos = static_cast<int32_t>(i); break; }
        }
        if (tgt_pos < 0 || legal_ids.empty()) {
            return ce_loss_and_grad(pool, h, target, weight, d_h, label_smooth);
        }
        const int32_t K = static_cast<int32_t>(legal_ids.size()), D = cfg.d_model;
        std::vector<float> logits(K);
        float max_l = -1e30f;
        for (int32_t i = 0; i < K; ++i) {
            float l = LinearParam::dot_f32(embed.w.data() + static_cast<size_t>(legal_ids[i]) * D, h, D);
            logits[i] = l;
            if (l > max_l) max_l = l;
        }
        double sum_e = 0.0;
        for (int32_t i = 0; i < K; ++i) {
            float e = fast_exp_scalar(logits[i] - max_l);
            logits[i] = e; sum_e += e;
        }
        float inv_e = static_cast<float>(1.0 / (sum_e + 1e-12));
        float loss = 0.0f;
        if (label_smooth > 0.0f) {
            float uni = label_smooth / static_cast<float>(K);
            double sum_logp = 0.0;
            for (int32_t i = 0; i < K; ++i) sum_logp += std::log(std::max(1e-12f, logits[i] * inv_e));
            loss = -weight * ((1.0f - label_smooth) * std::log(std::max(1e-12f, logits[tgt_pos] * inv_e))
                              + uni * static_cast<float>(sum_logp));
            if (d_h) {
                for (int32_t i = 0; i < K; ++i) {
                    float q = uni + ((i == tgt_pos) ? (1.0f - label_smooth) : 0.0f);
                    float g = (logits[i] * inv_e - q) * weight;
                    uint16_t v = legal_ids[i];
                    LinearParam::axpy_f32(d_h, embed.w.data() + static_cast<size_t>(v) * D, g, D);
                    LinearParam::axpy_f32(embed.g.data() + static_cast<size_t>(v) * D, h, g, D);
                }
            }
        } else {
            loss = -weight * std::log(std::max(1e-12f, logits[tgt_pos] * inv_e));
            if (d_h) {
                for (int32_t i = 0; i < K; ++i) {
                    float g = (logits[i] * inv_e - (i == tgt_pos ? 1.0f : 0.0f)) * weight;
                    uint16_t v = legal_ids[i];
                    LinearParam::axpy_f32(d_h, embed.w.data() + static_cast<size_t>(v) * D, g, D);
                    LinearParam::axpy_f32(embed.g.data() + static_cast<size_t>(v) * D, h, g, D);
                }
            }
        }
        return loss;
    }

    float ce_loss_and_grad(ThreadPool& pool, const float* h, uint16_t target, float weight,
                           float* d_h, float label_smooth = 0.0f) {
        if (target == tok::PAD || target >= cfg.vocab_size || weight == 0.0f) return 0.0f;
        const int32_t V = cfg.vocab_size, D = cfg.d_model;
        std::vector<float> logits(V);
        pool.run([&](int tid, int nt) {
            int32_t v0 = (V * tid) / nt, v1 = (V * (tid + 1)) / nt;
            for (int32_t v = v0; v < v1; ++v) {
                logits[v] = LinearParam::dot_f32(embed.w.data() + static_cast<size_t>(v) * D, h, D);
            }
        });
        float max_l = -1e30f;
        for (int32_t v = 0; v < V; ++v) if (logits[v] > max_l) max_l = logits[v];
        double sum_e = 0.0;
        for (int32_t v = 0; v < V; ++v) {
            float e = fast_exp_scalar(logits[v] - max_l);
            logits[v] = e; sum_e += e;
        }
        float inv_e = static_cast<float>(1.0 / (sum_e + 1e-12));
        float loss = 0.0f;
        if (label_smooth > 0.0f) {
            float uni = label_smooth / static_cast<float>(V);
            double sum_logp = 0.0;
            for (int32_t v = 0; v < V; ++v) sum_logp += std::log(std::max(1e-12f, logits[v] * inv_e));
            loss = -weight * ((1.0f - label_smooth) * std::log(std::max(1e-12f, logits[target] * inv_e))
                              + uni * static_cast<float>(sum_logp));
            if (d_h) {
                for (int32_t v = 0; v < V; ++v) {
                    float q = uni + ((v == target) ? (1.0f - label_smooth) : 0.0f);
                    float g = (logits[v] * inv_e - q) * weight;
                    LinearParam::axpy_f32(d_h, embed.w.data() + static_cast<size_t>(v) * D, g, D);
                    LinearParam::axpy_f32(embed.g.data() + static_cast<size_t>(v) * D, h, g, D);
                }
            }
        } else {
            loss = -weight * std::log(std::max(1e-12f, logits[target] * inv_e));
            if (d_h) {
                for (int32_t v = 0; v < V; ++v) {
                    float g = (logits[v] * inv_e - (v == target ? 1.0f : 0.0f)) * weight;
                    LinearParam::axpy_f32(d_h, embed.w.data() + static_cast<size_t>(v) * D, g, D);
                    LinearParam::axpy_f32(embed.g.data() + static_cast<size_t>(v) * D, h, g, D);
                }
            }
        }
        return loss;
    }

    // Two-Phase forward (no grad): Phase A [0..phase_split-1] ALWAYS uses R_prefill=2;
    // Phase B [phase_split..T-1] uses R_think (cloning r=min(r, R_prefill-1) state from Phase A).
    std::vector<float> forward_hidden(ThreadPool& pool, const uint16_t* tokens, int32_t T,
                                      int32_t phase_split, int32_t r_prefill, int32_t r_think,
                                      bool use_ste, int32_t bidir_prefix = tok::BIDIR_PREFIX) const {
        const int32_t D = cfg.d_model;
        const size_t TD = static_cast<size_t>(T) * D;
        const int32_t T_a = std::min(T, phase_split);
        const int32_t T_b = T - T_a;
        const int32_t Ra = std::max(1, std::min(cfg.max_loops, r_prefill));
        const int32_t Rb = std::max(1, std::min(cfg.max_loops, r_think));
        const float scale_a = 1.0f / std::sqrt(static_cast<float>(Ra));
        const float scale_b = 1.0f / std::sqrt(static_cast<float>(Rb));
        const size_t s_elems = static_cast<size_t>(cfg.n_heads) * cfg.head_dim() * cfg.head_dim();
        const int32_t bp = is_gen2 ? bidir_prefix : 0;

        std::vector<float> x(TD), xn(TD);
        for (int32_t t = 0; t < T; ++t) {
            uint16_t id = std::min<uint16_t>(tokens[t], uint16_t(cfg.vocab_size - 1));
            float* dst = x.data() + static_cast<size_t>(t) * D;
            std::memcpy(dst, embed.w.data() + static_cast<size_t>(id) * D, D * sizeof(float));
            if (is_gen2 && t < 64) {
                const float* re = rank_emb.w.data() + static_cast<size_t>(t >> 3) * D;
                const float* fe = file_emb.w.data() + static_cast<size_t>(t & 7) * D;
                for (int32_t d = 0; d < D; ++d) dst[d] += re[d] + fe[d];
            }
        }
        BlockCache tmp;
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) {
            block_fwd(pool, prelude[i], cfg, x.data(), T, 0, nullptr, nullptr, nullptr, 0, xn.data(), tmp, use_ste, bp);
            x.swap(xn);
        }
        std::vector<float> inj(TD);
        w_inject.forward(pool, x.data(), T, inj.data(), use_ste);

        // Phase A [0..T_a-1] at fixed Ra
        std::vector<float> xa(x.begin(), x.begin() + static_cast<size_t>(T_a) * D), xna(xa.size());
        std::vector<std::vector<BlockCache>> pre_core_c(Ra, std::vector<BlockCache>(cfg.core_layers));
        for (int32_t r = 0; r < Ra; ++r) {
            for (size_t i = 0; i < xa.size(); ++i) xa[i] += scale_a * inj[i];
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                block_fwd(pool, core[i], cfg, xa.data(), T_a, 0, nullptr, nullptr, nullptr, 0, xna.data(), pre_core_c[r][i], use_ste, bp);
                xa.swap(xna);
            }
        }
        std::copy(xa.begin(), xa.end(), x.begin());

        // Phase B [T_a..T-1] at Rb
        if (T_b > 0) {
            const size_t b_off = static_cast<size_t>(T_a) * D;
            std::vector<float> xb(x.begin() + b_off, x.end()), xnb(xb.size());
            for (int32_t r = 0; r < Rb; ++r) {
                int32_t src_r = std::min(r, Ra - 1);
                for (size_t i = 0; i < xb.size(); ++i) xb[i] += scale_b * inj[b_off + i];
                for (int32_t i = 0; i < cfg.core_layers; ++i) {
                    const BlockCache& pc = pre_core_c[src_r][i];
                    const float* s_init = core[i].is_gqa ? nullptr : (pc.S_hist.data() + static_cast<size_t>(T_a) * s_elems);
                    const float* kp = core[i].is_gqa ? pc.k_rope.data() : nullptr;
                    const float* vp = core[i].is_gqa ? pc.v.data() : nullptr;
                    block_fwd(pool, core[i], cfg, xb.data(), T_b, T_a, s_init, kp, vp, T_a, xnb.data(), tmp, use_ste, bp);
                    xb.swap(xnb);
                }
            }
            std::copy(xb.begin(), xb.end(), x.begin() + b_off);
        }

        for (int32_t i = 0; i < cfg.coda_layers; ++i) {
            block_fwd(pool, coda[i], cfg, x.data(), T, 0, nullptr, nullptr, nullptr, 0, xn.data(), tmp, use_ste, bp);
            x.swap(xn);
        }
        std::vector<float> h_final(TD), inv_rms_f(T);
        rmsnorm_fwd(x.data(), final_norm.w.data(), h_final.data(), inv_rms_f.data(), T, D, cfg.rms_eps);
        return h_final;
    }

    // Two-Phase forward + backward with Gen-2 Prefix-LM, 2D rank/file emb, and legal-move masked CE.
    float forward_backward_sample(ThreadPool& pool, const uint16_t* tokens, int32_t seq_len,
                                  int32_t out_start, int32_t out_end, int32_t pv_pos,
                                  int32_t move_tgt_idx, int32_t phase_split,
                                  int32_t r_prefill, int32_t r_think, bool use_ste,
                                  bool drop_cand = false, float label_smooth = 0.0f,
                                  float sample_weight = 1.0f,
                                  const std::vector<uint16_t>* legal_ids = nullptr,
                                  int32_t bidir_prefix = tok::BIDIR_PREFIX) {
        const int32_t T = seq_len - 1;
        const int32_t D = cfg.d_model;
        const size_t TD = static_cast<size_t>(T) * D;
        const int32_t T_a = std::min(T, phase_split);
        const int32_t T_b = T - T_a;
        const size_t TaD = static_cast<size_t>(T_a) * D;
        const size_t TbD = static_cast<size_t>(T_b) * D;
        const int32_t Ra = std::max(1, std::min(cfg.max_loops, r_prefill));
        const int32_t Rb = std::max(1, std::min(cfg.max_loops, r_think));
        const float scale_a = 1.0f / std::sqrt(static_cast<float>(Ra));
        const float scale_b = 1.0f / std::sqrt(static_cast<float>(Rb));
        const size_t s_elems = static_cast<size_t>(cfg.n_heads) * cfg.head_dim() * cfg.head_dim();
        const int32_t bp = is_gen2 ? bidir_prefix : 0;

        std::vector<uint16_t> in_toks(tokens, tokens + T);
        if (drop_cand && seq_len > tok::CAND2_TGT_IDX) {
            in_toks[tok::CAND1_TGT_IDX] = tok::PAD;
            in_toks[tok::CAND2_TGT_IDX] = tok::PAD;
        }
        std::vector<float> x(TD);
        for (int32_t t = 0; t < T; ++t) {
            uint16_t id = std::min<uint16_t>(in_toks[t], uint16_t(cfg.vocab_size - 1));
            float* dst = x.data() + static_cast<size_t>(t) * D;
            std::memcpy(dst, embed.w.data() + static_cast<size_t>(id) * D, D * sizeof(float));
            if (is_gen2 && t < 64) {
                const float* re = rank_emb.w.data() + static_cast<size_t>(t >> 3) * D;
                const float* fe = file_emb.w.data() + static_cast<size_t>(t & 7) * D;
                for (int32_t d = 0; d < D; ++d) dst[d] += re[d] + fe[d];
            }
        }

        std::vector<BlockCache> pre_c(cfg.prelude_layers);
        for (int32_t i = 0; i < cfg.prelude_layers; ++i) {
            std::vector<float> xn(TD);
            block_fwd(pool, prelude[i], cfg, x.data(), T, 0, nullptr, nullptr, nullptr, 0, xn.data(), pre_c[i], use_ste, bp);
            x.swap(xn);
        }
        std::vector<float> e_anchor = x, inj(TD);
        w_inject.forward(pool, e_anchor.data(), T, inj.data(), use_ste);

        // Phase A [0..T_a-1] at fixed Ra
        std::vector<float> xa(x.begin(), x.begin() + TaD);
        std::vector<std::vector<BlockCache>> core_a_c(Ra, std::vector<BlockCache>(cfg.core_layers));
        for (int32_t r = 0; r < Ra; ++r) {
            for (size_t i = 0; i < TaD; ++i) xa[i] += scale_a * inj[i];
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                std::vector<float> xna(TaD);
                block_fwd(pool, core[i], cfg, xa.data(), T_a, 0, nullptr, nullptr, nullptr, 0, xna.data(), core_a_c[r][i], use_ste, bp);
                xa.swap(xna);
            }
        }
        std::copy(xa.begin(), xa.end(), x.begin());

        // Phase B [T_a..T-1] at Rb
        std::vector<std::vector<BlockCache>> core_b_c(Rb, std::vector<BlockCache>(cfg.core_layers));
        if (T_b > 0) {
            std::vector<float> xb(x.begin() + TaD, x.end());
            for (int32_t r = 0; r < Rb; ++r) {
                int32_t src_r = std::min(r, Ra - 1);
                for (size_t i = 0; i < TbD; ++i) xb[i] += scale_b * inj[TaD + i];
                for (int32_t i = 0; i < cfg.core_layers; ++i) {
                    const BlockCache& pc = core_a_c[src_r][i];
                    const float* s_init = core[i].is_gqa ? nullptr : (pc.S_hist.data() + static_cast<size_t>(T_a) * s_elems);
                    const float* kp = core[i].is_gqa ? pc.k_rope.data() : nullptr;
                    const float* vp = core[i].is_gqa ? pc.v.data() : nullptr;
                    std::vector<float> xnb(TbD);
                    block_fwd(pool, core[i], cfg, xb.data(), T_b, T_a, s_init, kp, vp, T_a, xnb.data(), core_b_c[r][i], use_ste, bp);
                    xb.swap(xnb);
                }
            }
            std::copy(xb.begin(), xb.end(), x.begin() + TaD);
        }

        std::vector<BlockCache> coda_c(cfg.coda_layers);
        for (int32_t i = 0; i < cfg.coda_layers; ++i) {
            std::vector<float> xn(TD);
            block_fwd(pool, coda[i], cfg, x.data(), T, 0, nullptr, nullptr, nullptr, 0, xn.data(), coda_c[i], use_ste, bp);
            x.swap(xn);
        }
        std::vector<float> h_final(TD), inv_rms_f(T);
        rmsnorm_fwd(x.data(), final_norm.w.data(), h_final.data(), inv_rms_f.data(), T, D, cfg.rms_eps);

        std::vector<float> dh_final(TD, 0.0f);
        float total_loss = 0.0f, w_sum = 0.0f;
        for (int32_t tgt = out_start; tgt < out_end && tgt < seq_len; ++tgt) {
            if (tokens[tgt] == tok::PAD) continue;
            w_sum += (seq_len == tok::SEQ_LEN) ? token_loss_weight(tgt, move_tgt_idx)
                                               : ((tgt == move_tgt_idx) ? 2.0f : 1.0f);
        }
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        for (int32_t tgt = out_start; tgt < out_end && tgt < seq_len; ++tgt) {
            int32_t t = tgt - 1;
            if (t < 0 || t >= T || tokens[tgt] == tok::PAD) continue;
            float base_w = (seq_len == tok::SEQ_LEN) ? token_loss_weight(tgt, move_tgt_idx)
                                                     : ((tgt == move_tgt_idx) ? 2.0f : 1.0f);
            float ls = (seq_len == tok::SEQ_LEN && is_move_target_idx(tgt, move_tgt_idx)) ? label_smooth : (seq_len != tok::SEQ_LEN ? label_smooth : 0.0f);
            bool use_mask = legal_ids && !legal_ids->empty() &&
                            ((seq_len == tok::SEQ_LEN && is_root_move_target_idx(tgt, move_tgt_idx)) ||
                             (seq_len != tok::SEQ_LEN && tgt == move_tgt_idx));
            if (use_mask) {
                total_loss += ce_loss_and_grad_masked(pool, h_final.data() + static_cast<size_t>(t) * D,
                                                      tokens[tgt], *legal_ids, base_w * inv_w * sample_weight,
                                                      dh_final.data() + static_cast<size_t>(t) * D, ls);
            } else {
                total_loss += ce_loss_and_grad(pool, h_final.data() + static_cast<size_t>(t) * D,
                                               tokens[tgt], base_w * inv_w * sample_weight,
                                               dh_final.data() + static_cast<size_t>(t) * D, ls);
            }
        }

        if (pv_pos >= 0 && pv_pos < T && cfg.mtp_heads > 0) {
            const float* last_h = h_final.data() + static_cast<size_t>(pv_pos) * D;
            float* d_last_h = dh_final.data() + static_cast<size_t>(pv_pos) * D;
            int32_t mtp_valid = 0;
            for (int32_t m = 0; m < cfg.mtp_heads; ++m) {
                int32_t tgt = pv_pos + 2 + m;
                if (tgt < seq_len && tokens[tgt] != tok::PAD) ++mtp_valid;
            }
            float mtp_w = (mtp_valid > 0) ? (0.3f * sample_weight / static_cast<float>(mtp_valid)) : 0.0f;
            std::vector<float> mtp_h(D), d_mtp_h(D);
            for (int32_t m = 0; m < cfg.mtp_heads; ++m) {
                int32_t tgt = pv_pos + 2 + m;
                if (tgt >= seq_len || tokens[tgt] == tok::PAD) continue;
                mtp_adapters[m].forward(pool, last_h, 1, mtp_h.data(), use_ste);
                std::fill(d_mtp_h.begin(), d_mtp_h.end(), 0.0f);
                total_loss += ce_loss_and_grad(pool, mtp_h.data(), tokens[tgt], mtp_w, d_mtp_h.data(), label_smooth);
                mtp_adapters[m].backward(pool, last_h, d_mtp_h.data(), 1, d_last_h, use_ste);
            }
        }

        // Backward: Final Norm -> Coda -> Phase B -> Phase A -> Inject -> Prelude -> Embed (+ rank/file)
        std::vector<float> dx(TD, 0.0f);
        rmsnorm_bwd(x.data(), final_norm.w.data(), inv_rms_f.data(), dh_final.data(), final_norm.g.data(), dx.data(), T, D);
        for (int32_t i = cfg.coda_layers - 1; i >= 0; --i) {
            std::vector<float> dprev(TD, 0.0f);
            block_bwd(pool, coda[i], cfg, coda_c[i], dx.data(), T, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dprev.data(), use_ste, bp);
            dx.swap(dprev);
        }

        std::vector<std::vector<std::vector<float>>> dS_a(Ra, std::vector<std::vector<float>>(cfg.core_layers));
        std::vector<std::vector<std::vector<float>>> dK_a(Ra, std::vector<std::vector<float>>(cfg.core_layers));
        std::vector<std::vector<std::vector<float>>> dV_a(Ra, std::vector<std::vector<float>>(cfg.core_layers));
        for (int32_t r = 0; r < Ra; ++r) {
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                if (core[i].is_gqa) {
                    size_t kv_sz = static_cast<size_t>(T_a) * core[i].kv_dim;
                    dK_a[r][i].assign(kv_sz, 0.0f);
                    dV_a[r][i].assign(kv_sz, 0.0f);
                } else {
                    dS_a[r][i].assign(s_elems, 0.0f);
                }
            }
        }

        std::vector<float> dinj(TD, 0.0f);
        if (T_b > 0) {
            std::vector<float> dxb(dx.begin() + TaD, dx.end());
            for (int32_t r = Rb - 1; r >= 0; --r) {
                int32_t src_r = std::min(r, Ra - 1);
                for (int32_t i = cfg.core_layers - 1; i >= 0; --i) {
                    const BlockCache& pc = core_a_c[src_r][i];
                    std::vector<float> dprev(TbD, 0.0f);
                    if (core[i].is_gqa) {
                        block_bwd(pool, core[i], cfg, core_b_c[r][i], dxb.data(), T_b,
                                  nullptr, nullptr,
                                  pc.k_rope.data(), pc.v.data(),
                                  dK_a[src_r][i].data(), dV_a[src_r][i].data(),
                                  nullptr, nullptr, dprev.data(), use_ste, bp);
                    } else {
                        block_bwd(pool, core[i], cfg, core_b_c[r][i], dxb.data(), T_b,
                                  nullptr, dS_a[src_r][i].data(),
                                  nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, dprev.data(), use_ste, bp);
                    }
                    dxb.swap(dprev);
                }
                for (size_t i = 0; i < TbD; ++i) dinj[TaD + i] += scale_b * dxb[i];
            }
            std::copy(dxb.begin(), dxb.end(), dx.begin() + TaD);
        }

        std::vector<float> dxa(dx.begin(), dx.begin() + TaD);
        for (int32_t r = Ra - 1; r >= 0; --r) {
            for (int32_t i = cfg.core_layers - 1; i >= 0; --i) {
                std::vector<float> dprev(TaD, 0.0f);
                if (core[i].is_gqa) {
                    block_bwd(pool, core[i], cfg, core_a_c[r][i], dxa.data(), T_a,
                              nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                              dK_a[r][i].data(), dV_a[r][i].data(), dprev.data(), use_ste, bp);
                } else {
                    block_bwd(pool, core[i], cfg, core_a_c[r][i], dxa.data(), T_a,
                              dS_a[r][i].data(), nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, dprev.data(), use_ste, bp);
                }
                dxa.swap(dprev);
            }
            for (size_t i = 0; i < TaD; ++i) dinj[i] += scale_a * dxa[i];
        }
        std::copy(dxa.begin(), dxa.end(), dx.begin());

        w_inject.backward(pool, e_anchor.data(), dinj.data(), T, dx.data(), use_ste);
        for (int32_t i = cfg.prelude_layers - 1; i >= 0; --i) {
            std::vector<float> dprev(TD, 0.0f);
            block_bwd(pool, prelude[i], cfg, pre_c[i], dx.data(), T, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dprev.data(), use_ste, bp);
            dx.swap(dprev);
        }
        for (int32_t t = 0; t < T; ++t) {
            uint16_t id = std::min<uint16_t>(in_toks[t], uint16_t(cfg.vocab_size - 1));
            const float* gsrc = dx.data() + static_cast<size_t>(t) * D;
            LinearParam::axpy_f32(embed.g.data() + static_cast<size_t>(id) * D, gsrc, 1.0f, D);
            if (is_gen2 && t < 64) {
                LinearParam::axpy_f32(rank_emb.g.data() + static_cast<size_t>(t >> 3) * D, gsrc, 1.0f, D);
                LinearParam::axpy_f32(file_emb.g.data() + static_cast<size_t>(t & 7) * D, gsrc, 1.0f, D);
            }
        }
        return total_loss;
    }

    uint16_t pick_cand_fp32(const float* h, const std::vector<uint16_t>& cands) const {
        const int32_t D = cfg.d_model;
        uint16_t best_id = cands[0];
        float best_sc = -1e30f;
        for (uint16_t id : cands) {
            float sc = LinearParam::dot_f32(embed.w.data() + static_cast<size_t>(id) * D, h, D);
            if (sc > best_sc) { best_sc = sc; best_id = id; }
        }
        return best_id;
    }

    EvalMetrics evaluate_dp(ThreadPool& pool, std::vector<TrainModel>& workers,
                            std::vector<ThreadPool>& dp_inner,
                            const std::vector<BldSample>& val,
                            size_t max_loss_samples, size_t ar_samples = 100) {
        EvalMetrics em;
        const int32_t T = tok::SEQ_LEN - 1, D = cfg.d_model;
        const int32_t n_dp = static_cast<int32_t>(workers.size());

        // 1. Clean reweighted val_loss + m2 opponent top-1 on strided samples (DP across workers)
        size_t nl = std::min(val.size(), max_loss_samples);
        std::vector<double> loc_loss(n_dp, 0.0);
        std::vector<size_t> loc_nl(n_dp, 0), loc_nm2(n_dp, 0), loc_m2h(n_dp, 0);
        std::atomic<size_t> next_eval{0};
        pool.run([&](int tid, int nt) {
            (void)nt;
            if (tid >= n_dp) return;
            TrainModel& wm = workers[tid];
            ThreadPool& inner = dp_inner[tid];
            std::vector<float> mtp_h(D);
            size_t i = 0;
            while ((i = next_eval.fetch_add(1, std::memory_order_relaxed)) < nl) {
                const auto& s = val[(i * val.size()) / nl];
                int32_t r_think = tok::r_tok_to_loops(s.tokens[tok::R_TGT_IDX]);
                std::vector<float> h = wm.forward_hidden(inner, s.tokens, T, tok::PHASE_SPLIT, tok::R_PREFILL, r_think, true);

                float w_sum = 0.0f;
                for (int32_t tgt = tok::IN_LEN; tgt < tok::OUT_END; ++tgt) {
                    if (s.tokens[tgt] != tok::PAD) w_sum += token_loss_weight(tgt, tok::MOVE_TGT_IDX);
                }
                float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
                float sloss = 0.0f;
                auto legal_ids = extract_legal_ids(s.tokens);
                for (int32_t tgt = tok::IN_LEN; tgt < tok::OUT_END; ++tgt) {
                    if (s.tokens[tgt] == tok::PAD) continue;
                    float wt = token_loss_weight(tgt, tok::MOVE_TGT_IDX) * inv_w;
                    if (is_root_move_target_idx(tgt, tok::MOVE_TGT_IDX) && !legal_ids.empty()) {
                        sloss += wm.ce_loss_and_grad_masked(inner, h.data() + static_cast<size_t>(tgt - 1) * D,
                                                            s.tokens[tgt], legal_ids, wt, nullptr, 0.0f);
                    } else {
                        sloss += wm.ce_loss_and_grad(inner, h.data() + static_cast<size_t>(tgt - 1) * D,
                                                     s.tokens[tgt], wt, nullptr, 0.0f);
                    }
                }
                for (int32_t m = 0; m < cfg.mtp_heads; ++m) {
                    int32_t tgt = tok::PV_POS + 2 + m;
                    if (s.tokens[tgt] == tok::PAD) continue;
                    wm.mtp_adapters[m].forward(inner, h.data() + static_cast<size_t>(tok::PV_POS) * D, 1, mtp_h.data(), true);
                    sloss += wm.ce_loss_and_grad(inner, mtp_h.data(), s.tokens[tgt], 0.3f / cfg.mtp_heads, nullptr);
                }
                loc_loss[tid] += sloss;

                ChessBoard board;
                board.from_input_tokens(s.tokens);
                uint16_t tgt_m1 = s.tokens[tok::MOVE_TGT_IDX];
                uint16_t tgt_m2 = s.tokens[tok::M2_PV_TGT];
                Move m1_mv;
                if (tgt_m2 >= tok::MOVE_BASE && board.find_uci_move(tok::move_vocab().decode(tgt_m1), m1_mv)) {
                    board.make_move(m1_mv);
                    auto opp_legal = board.generate_legal();
                    if (!opp_legal.empty()) {
                        std::vector<uint16_t> nc;
                        nc.reserve(opp_legal.size());
                        for (const auto& om : opp_legal) nc.push_back(tok::move_vocab().encode(om.to_uci()));
                        ++loc_nm2[tid];
                        if (wm.pick_cand_fp32(h.data() + static_cast<size_t>(tok::M2_PV_TGT - 1) * D, nc) == tgt_m2) ++loc_m2h[tid];
                    }
                }
                ++loc_nl[tid];
            }
        });
        size_t m2_hit1 = 0;
        for (int32_t w = 0; w < n_dp; ++w) {
            em.val_loss += loc_loss[w];
            em.n_loss += loc_nl[w];
            em.n_m2 += loc_nm2[w];
            m2_hit1 += loc_m2h[w];
        }
        if (em.n_loss) em.val_loss /= double(em.n_loss);
        em.m2_top1 = em.n_m2 ? (100.0 * double(m2_hit1) / double(em.n_m2)) : 0.0;

        // 2. True Free-Run Autoregressive Eval on strided val samples (zero teacher-forcing, DP across workers!)
        size_t na = std::min(val.size(), ar_samples);
        std::vector<uint16_t> t_cands = {tok::T_INST, tok::T_FAST, tok::T_MED, tok::T_LONG, tok::T_DEEP};
        std::vector<uint16_t> tag_cands = {tok::TAG_QUIET, tok::TAG_CAPTURE, tok::TAG_CHECK, tok::TAG_PROMO, tok::TAG_ENDGAME};
        std::vector<uint16_t> threat_cands;
        for (uint16_t id = tok::THREAT_BASE; id <= tok::THREAT_NONE; ++id) threat_cands.push_back(id);
        std::vector<uint16_t> ev_cands;
        for (uint16_t id = tok::EV_BASE; id < tok::EV_BASE + 11; ++id) ev_cands.push_back(id);

        std::vector<size_t> loc_nar(n_dp, 0), loc_h1(n_dp, 0), loc_h3(n_dp, 0), loc_th(n_dp, 0), loc_tb(n_dp, 0);
        std::vector<size_t> loc_ne6(n_dp, 0), loc_e6h(n_dp, 0), loc_ne25(n_dp, 0), loc_e25h(n_dp, 0);
        std::atomic<size_t> next_ar{0};
        pool.run([&](int tid, int nt) {
            (void)nt;
            if (tid >= n_dp) return;
            TrainModel& wm = workers[tid];
            ThreadPool& inner = dp_inner[tid];
            std::vector<float> mtp_h(D);
            size_t i = 0;
            while ((i = next_ar.fetch_add(1, std::memory_order_relaxed)) < na) {
                const auto& s = val[(i * val.size()) / na];
                ChessBoard board;
                board.from_input_tokens(s.tokens);
                auto legal = board.generate_legal();
                if (legal.empty()) continue;
                std::vector<uint16_t> mv_cands;
                mv_cands.reserve(legal.size());
                for (const auto& mv : legal) mv_cands.push_back(tok::move_vocab().encode(mv.to_uci()));

                uint16_t seq[tok::SEQ_LEN];
                std::memcpy(seq, s.tokens, tok::IN_LEN * sizeof(uint16_t));

                // Phase A [0..77] -> predict <T_BIN> (78) & <Rx> (79) at fixed R_PREFILL=2
                std::vector<float> h = wm.forward_hidden(inner, seq, tok::IN_LEN, tok::PHASE_SPLIT, tok::R_PREFILL, tok::R_PREFILL, true);
                uint16_t t_tok = wm.pick_cand_fp32(h.data() + static_cast<size_t>(tok::IN_LEN - 1) * D, t_cands);
                uint16_t r_tok = tok::t_tok_to_r_tok(t_tok);
                int32_t r_think = tok::r_tok_to_loops(r_tok);
                seq[78] = t_tok; seq[79] = r_tok;
                if (t_tok == s.tokens[78]) ++loc_tb[tid];

                auto step_hidden = [&](int32_t cur_len) {
                    return wm.forward_hidden(inner, seq, cur_len, tok::PHASE_SPLIT, tok::R_PREFILL, r_think, true);
                };
                h = step_hidden(80);
                seq[80] = wm.pick_cand_fp32(h.data() + static_cast<size_t>(79) * D, tag_cands);
                h = step_hidden(81);
                uint16_t th_tok = wm.pick_cand_fp32(h.data() + static_cast<size_t>(80) * D, threat_cands);
                seq[81] = th_tok;
                if (th_tok == s.tokens[81]) ++loc_th[tid];

                seq[82] = tok::CAND;
                h = step_hidden(83);
                uint16_t c1 = wm.pick_cand_fp32(h.data() + static_cast<size_t>(82) * D, mv_cands);
                seq[83] = c1;
                std::vector<uint16_t> c2_cands;
                for (uint16_t id : mv_cands) if (id != c1) c2_cands.push_back(id);
                if (c2_cands.empty()) c2_cands = mv_cands;
                h = step_hidden(84);
                seq[84] = wm.pick_cand_fp32(h.data() + static_cast<size_t>(83) * D, c2_cands);

                h = step_hidden(85);
                seq[85] = wm.pick_cand_fp32(h.data() + static_cast<size_t>(84) * D, ev_cands);
                seq[86] = tok::PV;
                h = step_hidden(87);
                uint16_t pv1 = wm.pick_cand_fp32(h.data() + static_cast<size_t>(86) * D, mv_cands);
                seq[87] = pv1;
                ChessBoard sim = board;
                Move pm;
                if (sim.find_uci_move(tok::move_vocab().decode(pv1), pm)) sim.make_move(pm);
                for (int32_t m = 0; m < 3; ++m) {
                    seq[88 + m] = tok::EOS;
                    auto nl_m = sim.generate_legal();
                    if (nl_m.empty() || m >= cfg.mtp_heads) continue;
                    std::vector<uint16_t> nc;
                    for (const auto& nm : nl_m) nc.push_back(tok::move_vocab().encode(nm.to_uci()));
                    wm.mtp_adapters[m].forward(inner, h.data() + static_cast<size_t>(86) * D, 1, mtp_h.data(), true);
                    uint16_t bid = wm.pick_cand_fp32(mtp_h.data(), nc);
                    seq[88 + m] = bid;
                    Move mm;
                    if (sim.find_uci_move(tok::move_vocab().decode(bid), mm)) sim.make_move(mm);
                }
                seq[91] = tok::THINK_CLOSE;
                seq[92] = tok::MOVE_TOK;
                h = step_hidden(93);

                const float* hm = h.data() + static_cast<size_t>(92) * D;
                std::vector<std::pair<float, uint16_t>> scored;
                scored.reserve(mv_cands.size());
                for (uint16_t id : mv_cands) {
                    scored.push_back({LinearParam::dot_f32(wm.embed.w.data() + static_cast<size_t>(id) * D, hm, D), id});
                }
                std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                uint16_t tgt_m1 = s.tokens[tok::MOVE_TGT_IDX];
                bool hit1 = (scored[0].second == tgt_m1);
                if (hit1) ++loc_h1[tid];
                if (s.tokens[70] == tok::ELO_BASE + 0) { ++loc_ne6[tid]; if (hit1) ++loc_e6h[tid]; }
                else if (s.tokens[70] == tok::ELO_BASE + 6) { ++loc_ne25[tid]; if (hit1) ++loc_e25h[tid]; }
                for (size_t k = 0; k < std::min<size_t>(3, scored.size()); ++k) {
                    if (scored[k].second == tgt_m1) { ++loc_h3[tid]; break; }
                }
                ++loc_nar[tid];
            }
        });
        size_t ar_h1 = 0, ar_h3 = 0, ar_th = 0, ar_tb = 0, e6_h = 0, e25_h = 0;
        for (int32_t w = 0; w < n_dp; ++w) {
            em.n_ar += loc_nar[w];
            ar_h1 += loc_h1[w]; ar_h3 += loc_h3[w]; ar_th += loc_th[w]; ar_tb += loc_tb[w];
            em.n_e600 += loc_ne6[w]; e6_h += loc_e6h[w];
            em.n_e2500 += loc_ne25[w]; e25_h += loc_e25h[w];
        }
        if (em.n_ar) {
            em.ar_m1_top1 = 100.0 * double(ar_h1) / double(em.n_ar);
            em.ar_m1_top3 = 100.0 * double(ar_h3) / double(em.n_ar);
            em.ar_threat_acc = 100.0 * double(ar_th) / double(em.n_ar);
            em.ar_t_bin_acc = 100.0 * double(ar_tb) / double(em.n_ar);
        }
        em.ar_e600_m1 = em.n_e600 ? (100.0 * double(e6_h) / double(em.n_e600)) : 0.0;
        em.ar_e2500_m1 = em.n_e2500 ? (100.0 * double(e25_h) / double(em.n_e2500)) : 0.0;
        return em;
    }

    bool save_bl15(const std::string& path) const {
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        if (!os) return false;
        const char magic[4] = {'B', 'L', '1', is_gen2 ? '6' : '5'};
        os.write(magic, 4);
        os.write(reinterpret_cast<const char*>(&cfg), sizeof(ModelConfig));
        const int32_t V = cfg.vocab_size, D = cfg.d_model;
        std::vector<int8_t> eq8(static_cast<size_t>(V) * D);
        std::vector<float> esc(V);
        for (int32_t v = 0; v < V; ++v) {
            int32_t dummy = 0;
            esc[v] = quantize_absmax_i8(embed.w.data() + static_cast<size_t>(v) * D, D, D,
                                        eq8.data() + static_cast<size_t>(v) * D, dummy);
        }
        os.write(reinterpret_cast<const char*>(eq8.data()), static_cast<std::streamsize>(eq8.size()));
        os.write(reinterpret_cast<const char*>(esc.data()), static_cast<std::streamsize>(esc.size() * sizeof(float)));
        if (is_gen2) {
            write_f32_vec(os, rank_emb.w);
            write_f32_vec(os, file_emb.w);
        }
        for (const auto& b : prelude) b.write_bl15(os);
        for (const auto& b : core) b.write_bl15(os);
        for (const auto& b : coda) b.write_bl15(os);
        w_inject.write_packed(os);
        write_f32_vec(os, final_norm.w);
        for (const auto& m : mtp_adapters) m.write_packed(os);
        return static_cast<bool>(os);
    }

    bool save_ckpt(const std::string& path, int32_t step, uint64_t cursor, float best_val) {
        std::string tmp_path = path + ".tmp";
        {
            std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
            if (!os) return false;
            auto ps = all_params();
            bool has_ema = !ps.empty() && ps[0]->ema_w.size() == ps[0]->w.size();
            const char magic[4] = {'B', 'L', 'T', is_gen2 ? '3' : (has_ema ? '2' : '1')};
            os.write(magic, 4);
            os.write(reinterpret_cast<const char*>(&cfg), sizeof(ModelConfig));
            os.write(reinterpret_cast<const char*>(&step), sizeof(int32_t));
            os.write(reinterpret_cast<const char*>(&cursor), sizeof(uint64_t));
            os.write(reinterpret_cast<const char*>(&best_val), sizeof(float));
            if (is_gen2) {
                uint8_t ema_flag = has_ema ? 1 : 0;
                os.write(reinterpret_cast<const char*>(&ema_flag), 1);
            }
            for (auto* p : ps) {
                write_f32_vec(os, p->w);
                write_f32_vec(os, p->m);
                write_f32_vec(os, p->v);
                if (has_ema) write_f32_vec(os, p->ema_w);
            }
            os.flush();
            if (!os) return false;
        }
        return std::rename(tmp_path.c_str(), path.c_str()) == 0;
    }

    bool load_ckpt(const std::string& path, int32_t& step, uint64_t& cursor, float& best_val, bool& loaded_ema) {
        std::ifstream is(path, std::ios::binary);
        if (!is) return false;
        char magic[4] = {};
        if (!is.read(magic, 4)) return false;
        bool is_v1 = (std::memcmp(magic, "BLT1", 4) == 0);
        bool is_v2 = (std::memcmp(magic, "BLT2", 4) == 0);
        bool is_v3 = (std::memcmp(magic, "BLT3", 4) == 0);
        if (!is_v1 && !is_v2 && !is_v3) return false;
        ModelConfig file_cfg;
        if (!is.read(reinterpret_cast<char*>(&file_cfg), sizeof(ModelConfig))) return false;
        if (!is.read(reinterpret_cast<char*>(&step), sizeof(int32_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&cursor), sizeof(uint64_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&best_val), sizeof(float))) return false;
        loaded_ema = is_v2;
        if (is_v3) {
            uint8_t ef = 0;
            if (!is.read(reinterpret_cast<char*>(&ef), 1)) return false;
            loaded_ema = (ef != 0);
        }
        init(file_cfg, 42, is_v3);
        for (auto* p : all_params()) {
            if (!read_f32_vec(is, p->w) || !read_f32_vec(is, p->m) || !read_f32_vec(is, p->v)) return false;
            if (loaded_ema && !read_f32_vec(is, p->ema_w)) return false;
            p->g.assign(p->w.size(), 0.0f);
        }
        return true;
    }
};

// ============================================================================
// 5. Finite-Difference Gradient Check
// ============================================================================
static int run_grad_check(float label_smooth = 0.0f, float tactical_boost = 1.0f) {
    ThreadPool pool(1);
    ModelConfig cfg;
    cfg.vocab_size = 32; cfg.d_model = 16; cfg.d_ff = 32; cfg.n_heads = 2; cfg.n_kv_heads = 1;
    cfg.window_size = 8; cfg.prelude_layers = 1; cfg.core_layers = 2; cfg.coda_layers = 1;
    cfg.gqa_every = 2; cfg.mtp_heads = 3; cfg.max_loops = 4;

    TrainModel model;
    model.init(cfg, 7, true);
    const uint16_t seq[14] = {1, 5, 8, 12, 3, 7, 10, 14, 19, 22, 25, 21, 2, 0};
    const std::vector<uint16_t> test_legal = {15, 19, 20, 21, 22, 25};
    auto ps = model.all_params();
    // Test Gen-2: bidir_prefix=6, Two-Phase phase_split=7, r_prefill=2, r_think=4, rank/file emb, masked CE
    std::vector<std::pair<std::string, Param*>> checks = {
        {"embed", &model.embed},
        {"rank_emb", &model.rank_emb},
        {"file_emb", &model.file_emb},
        {"pre.w_q", &model.prelude[0].w_q.weight},
        {"pre.w_alpha", &model.prelude[0].w_gate_alpha.weight},
        {"pre.w_ff_gate", &model.prelude[0].w_ff_gate.weight},
        {"pre.norm_attn", &model.prelude[0].norm_attn},
        {"core0.gla.w_k", &model.core[0].w_k.weight},
        {"core1.gqa.w_q", &model.core[1].w_q.weight},
        {"core1.gqa.w_k", &model.core[1].w_k.weight},
        {"core1.gqa.w_v", &model.core[1].w_v.weight},
        {"core1.gqa.w_o", &model.core[1].w_o.weight},
        {"core1.norm_ffn", &model.core[1].norm_ffn},
        {"w_inject", &model.w_inject.weight},
        {"coda.w_ff_down", &model.coda[0].w_ff_down.weight},
        {"final_norm", &model.final_norm},
        {"mtp0", &model.mtp_adapters[0].weight},
        {"mtp2", &model.mtp_adapters[2].weight},
    };
    float worst_rel = 0.0f;
    bool all_ok = true;
    for (auto& [name, p] : checks) {
        const float eps = (name == "embed" || name == "rank_emb" || name == "file_emb") ? 2e-3f : 1e-2f;
        for (auto* q : ps) q->zero_grad();
        model.forward_backward_sample(pool, seq, 14, 7, 13, 6, 11, 7, 2, 4, false, false, label_smooth, tactical_boost, &test_legal, 6);
        std::vector<float> saved_g = p->g;
        size_t idxs[3] = {0, p->w.size() / 2, p->w.size() - 1};
        if (name == "embed") { idxs[0] = seq[1] * 16 + 3; idxs[1] = seq[8] * 16 + 5; idxs[2] = seq[11] * 16 + 7; }
        else if (name == "rank_emb") { idxs[0] = 0; idxs[1] = 16 + 5; idxs[2] = 15; }
        else if (name == "file_emb") { idxs[0] = 0; idxs[1] = 3 * 16 + 7; idxs[2] = 6 * 16 + 15; }
        float max_rel = 0.0f;
        bool ok = true;
        for (size_t idx : idxs) {
            float orig = p->w[idx], ana = saved_g[idx];
            p->w[idx] = orig + eps;
            for (auto* q : ps) q->zero_grad();
            float lp = model.forward_backward_sample(pool, seq, 14, 7, 13, 6, 11, 7, 2, 4, false, false, label_smooth, tactical_boost, &test_legal, 6);
            p->w[idx] = orig - eps;
            for (auto* q : ps) q->zero_grad();
            float lm = model.forward_backward_sample(pool, seq, 14, 7, 13, 6, 11, 7, 2, 4, false, false, label_smooth, tactical_boost, &test_legal, 6);
            p->w[idx] = orig;
            float num = (lp - lm) / (2.0f * eps);
            float abs_err = std::fabs(ana - num);
            float scale = std::max(std::fabs(ana), std::fabs(num));
            float rel = abs_err / std::max(1e-3f, scale);
            max_rel = std::max(max_rel, rel);
            if (abs_err > 1e-4f + 5e-3f * scale) ok = false;
        }
        if (!ok) all_ok = false;
        worst_rel = std::max(worst_rel, max_rel);
        std::cout << "  grad-check " << std::left << std::setw(18) << name
                  << " max_rel_err=" << std::scientific << max_rel << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    }
    std::cout << "Overall grad-check: " << (all_ok ? "PASS" : "FAIL") << " (worst_rel=" << worst_rel << std::fixed << ")\n";
    return all_ok ? 0 : 1;
}

// ============================================================================
// 5b. Vulkan Compute Batched Forward/Backward (Hybrid + Multi-GEMM + Cached W_eff + Reused WS)
// ============================================================================
static inline bool should_use_vk(uint32_t M, uint32_t N, uint32_t K, bool force_vk) {
    return force_vk || (M >= 192u && (uint64_t(M) * uint64_t(N) * uint64_t(K) >= 2000000ULL));
}

static const float* get_lp_w(const LinearParam& lp, bool use_ste, std::vector<float>& tmp) {
    if (lp.shared_w_eff) return lp.shared_w_eff;
    if (lp.cache_valid && !lp.w_eff_cache.empty()) return lp.w_eff_cache.data();
    lp.quantize_w(tmp, use_ste);
    return tmp.data();
}

static void cpu_gemm_nt_pool(ThreadPool& pool, uint32_t M, uint32_t N, uint32_t K,
                             const float* A, const float* B, float* C) {
    pool.run([&](int tid, int nt) {
        uint32_t o0 = (N * tid) / nt, o1 = (N * (tid + 1)) / nt;
        for (uint32_t n = o0; n < o1; ++n) {
            const float* br = B + static_cast<size_t>(n) * K;
            for (uint32_t m = 0; m < M; ++m) {
                C[static_cast<size_t>(m) * N + n] = LinearParam::dot_f32(A + static_cast<size_t>(m) * K, br, K);
            }
        }
    });
}

static void cpu_linear_bwd_pool(ThreadPool& pool, LinearParam& lp, const float* x_eff,
                                const float* dy, int32_t M, float* dx, float dx_beta, bool use_ste) {
    std::vector<float> tmp_w;
    const float* wp = get_lp_w(lp, use_ste, tmp_w);
    pool.run([&](int tid, int nt) {
        int32_t o0 = (lp.out_dim * tid) / nt, o1 = (lp.out_dim * (tid + 1)) / nt;
        for (int32_t o = o0; o < o1; ++o) {
            float* gr = lp.weight.g.data() + static_cast<size_t>(o) * lp.in_dim;
            for (int32_t t = 0; t < M; ++t) {
                float g = dy[static_cast<size_t>(t) * lp.out_dim + o];
                if (g != 0.0f) LinearParam::axpy_f32(gr, x_eff + static_cast<size_t>(t) * lp.in_dim, g, lp.in_dim);
            }
        }
    });
    if (dx) {
        pool.run([&](int tid, int nt) {
            int32_t t0 = (M * tid) / nt, t1 = (M * (tid + 1)) / nt;
            for (int32_t t = t0; t < t1; ++t) {
                float* dxr = dx + static_cast<size_t>(t) * lp.in_dim;
                if (dx_beta == 0.0f) std::memset(dxr, 0, static_cast<size_t>(lp.in_dim) * sizeof(float));
                else if (dx_beta != 1.0f) for (int32_t i = 0; i < lp.in_dim; ++i) dxr[i] *= dx_beta;
                const float* dyr = dy + static_cast<size_t>(t) * lp.out_dim;
                for (int32_t o = 0; o < lp.out_dim; ++o) {
                    float g = dyr[o];
                    if (g != 0.0f) LinearParam::axpy_f32(dxr, wp + static_cast<size_t>(o) * lp.in_dim, g, lp.in_dim);
                }
            }
        });
    }
}

static bool vk_linear_fwd(VkGemm& vk, ThreadPool& pool, const LinearParam& lp,
                          const float* x, int32_t M, float* y, bool use_ste,
                          std::vector<float>& x_eff_out, bool force_vk) {
    LinearParam::quantize_x(x, M, lp.in_dim, x_eff_out, use_ste);
    if (!should_use_vk(M, lp.out_dim, lp.in_dim, force_vk)) {
        std::vector<float> tmp_w;
        cpu_gemm_nt_pool(pool, M, lp.out_dim, lp.in_dim, x_eff_out.data(), get_lp_w(lp, use_ste, tmp_w), y);
        return true;
    }
    if (lp.vk_w_id >= 0) {
        return vk.gemm_cached_b(static_cast<uint32_t>(M), static_cast<uint32_t>(lp.out_dim), static_cast<uint32_t>(lp.in_dim),
                                x_eff_out.data(), false, lp.vk_w_id, true, y, 0.0f);
    }
    std::vector<float> tmp_w;
    return vk.gemm(static_cast<uint32_t>(M), static_cast<uint32_t>(lp.out_dim), static_cast<uint32_t>(lp.in_dim),
                   x_eff_out.data(), false, get_lp_w(lp, use_ste, tmp_w), true, y, 0.0f);
}

// Batched multi-output linear forward sharing a single X_eff upload & 1 VkFence submit.
static bool vk_multi_linear_fwd(VkGemm& vk, ThreadPool& pool,
                                const float* x_eff, int32_t M, int32_t K,
                                const LinearParam* const* lps, float* const* outs, int32_t count,
                                bool use_ste, bool force_vk) {
    if (count == 0) return true;
    if (!should_use_vk(M, lps[0]->out_dim, K, force_vk)) {
        for (int32_t i = 0; i < count; ++i) {
            std::vector<float> tmp_w;
            cpu_gemm_nt_pool(pool, M, lps[i]->out_dim, K, x_eff, get_lp_w(*lps[i], use_ste, tmp_w), outs[i]);
        }
        return true;
    }
    bool all_cached = true;
    size_t bytes_a = static_cast<size_t>(M) * K * sizeof(float);
    size_t total_c = 0;
    std::vector<size_t> off_c(count), len_c(count);
    for (int32_t i = 0; i < count; ++i) {
        if (lps[i]->vk_w_id < 0) all_cached = false;
        len_c[i] = static_cast<size_t>(M) * lps[i]->out_dim * sizeof(float);
        off_c[i] = total_c;
        total_c += vk.align_bytes(len_c[i]);
    }
    if (!all_cached) {
        for (int32_t i = 0; i < count; ++i) {
            std::vector<float> tmp_w;
            if (!vk.gemm(M, lps[i]->out_dim, K, x_eff, false, get_lp_w(*lps[i], use_ste, tmp_w), true, outs[i], 0.0f)) return false;
        }
        return true;
    }
    if (!vk.ensure_capacity(bytes_a, 16, total_c)) return false;
    std::memcpy(vk.ptr_a(), x_eff, bytes_a);
    vk.begin_batch();
    for (int32_t i = 0; i < count; ++i) {
        size_t len_b = static_cast<size_t>(K) * lps[i]->out_dim * sizeof(float);
        vk.enqueue_gemm({-1, 0, bytes_a, lps[i]->vk_w_id, 0, len_b, off_c[i], len_c[i],
                         static_cast<uint32_t>(M), static_cast<uint32_t>(lps[i]->out_dim), static_cast<uint32_t>(K),
                         false, true, 0.0f});
    }
    if (!vk.submit_and_wait()) return false;
    const uint8_t* cbase = reinterpret_cast<const uint8_t*>(vk.ptr_c());
    for (int32_t i = 0; i < count; ++i) std::memcpy(outs[i], cbase + off_c[i], len_c[i]);
    return true;
}

// Single-fence pair backward: dW += dY^T @ X_eff AND optional dX = dx_beta*dX + dY @ W_eff
static bool vk_linear_bwd(VkGemm& vk, ThreadPool& pool, LinearParam& lp, const float* x_eff, const float* dy,
                          int32_t M, float* dx, float dx_beta, bool use_ste, bool force_vk) {
    if (!should_use_vk(M, lp.out_dim, lp.in_dim, force_vk)) {
        cpu_linear_bwd_pool(pool, lp, x_eff, dy, M, dx, dx_beta, use_ste);
        return true;
    }
    if (lp.vk_w_id < 0) {
        std::vector<float> tmp_w;
        const float* wp = get_lp_w(lp, use_ste, tmp_w);
        if (!vk.gemm(lp.out_dim, lp.in_dim, M, dy, true, x_eff, false, lp.weight.g.data(), 1.0f)) return false;
        if (dx && !vk.gemm(M, lp.in_dim, lp.out_dim, dy, false, wp, false, dx, dx_beta)) return false;
        return true;
    }
    size_t bytes_dy = static_cast<size_t>(M) * lp.out_dim * sizeof(float);
    size_t bytes_xe = static_cast<size_t>(M) * lp.in_dim * sizeof(float);
    size_t bytes_dw = static_cast<size_t>(lp.out_dim) * lp.in_dim * sizeof(float);
    size_t off_dx = vk.align_bytes(bytes_dw);
    size_t bytes_dx = dx ? bytes_xe : 0;
    if (!vk.ensure_capacity(bytes_dy, bytes_xe, off_dx + bytes_dx)) return false;
    std::memcpy(vk.ptr_a(), dy, bytes_dy);
    std::memcpy(vk.ptr_b(), x_eff, bytes_xe);
    uint8_t* cbase = reinterpret_cast<uint8_t*>(vk.ptr_c());
    std::memcpy(cbase, lp.weight.g.data(), bytes_dw);
    if (dx && dx_beta != 0.0f) std::memcpy(cbase + off_dx, dx, bytes_dx);
    vk.begin_batch();
    vk.enqueue_gemm({-1, 0, bytes_dy, -2, 0, bytes_xe, 0, bytes_dw,
                     static_cast<uint32_t>(lp.out_dim), static_cast<uint32_t>(lp.in_dim), static_cast<uint32_t>(M),
                     true, false, 1.0f});
    if (dx) {
        vk.enqueue_gemm({-1, 0, bytes_dy, lp.vk_w_id, 0, bytes_dw, off_dx, bytes_dx,
                         static_cast<uint32_t>(M), static_cast<uint32_t>(lp.in_dim), static_cast<uint32_t>(lp.out_dim),
                         false, false, dx_beta});
    }
    if (!vk.submit_and_wait()) return false;
    std::memcpy(lp.weight.g.data(), cbase, bytes_dw);
    if (dx) std::memcpy(dx, cbase + off_dx, bytes_dx);
    return true;
}

// Batched multi-linear backward sharing one X_eff: all dW += dY_i^T @ X_eff in 1 submit, all dX_i in 1 submit!
static bool vk_multi_linear_bwd(VkGemm& vk, ThreadPool& pool,
                                const float* x_eff, int32_t M, int32_t K,
                                LinearParam* const* lps, const float* const* dys, int32_t count,
                                float* dx_sum, bool use_ste, bool force_vk) {
    if (count == 0) return true;
    if (!should_use_vk(M, lps[0]->out_dim, K, force_vk)) {
        for (int32_t i = 0; i < count; ++i) {
            cpu_linear_bwd_pool(pool, *lps[i], x_eff, dys[i], M, dx_sum, (i == 0 ? 0.0f : 1.0f), use_ste);
        }
        return true;
    }
    bool all_cached = true;
    size_t bytes_xe = static_cast<size_t>(M) * K * sizeof(float);
    size_t total_a = 0, total_dw = 0, total_dx = 0;
    std::vector<size_t> off_a(count), len_a(count), off_dw(count), len_dw(count), off_dx(count);
    for (int32_t i = 0; i < count; ++i) {
        if (lps[i]->vk_w_id < 0) all_cached = false;
        len_a[i] = static_cast<size_t>(M) * lps[i]->out_dim * sizeof(float);
        off_a[i] = total_a; total_a += vk.align_bytes(len_a[i]);
        len_dw[i] = static_cast<size_t>(lps[i]->out_dim) * K * sizeof(float);
        off_dw[i] = total_dw; total_dw += vk.align_bytes(len_dw[i]);
        off_dx[i] = total_dx; total_dx += vk.align_bytes(bytes_xe);
    }
    if (!all_cached) {
        for (int32_t i = 0; i < count; ++i) {
            if (!vk_linear_bwd(vk, pool, *lps[i], x_eff, dys[i], M, dx_sum, (i == 0 ? 0.0f : 1.0f), use_ste, force_vk)) return false;
        }
        return true;
    }
    if (!vk.ensure_capacity(total_a, bytes_xe, std::max(total_dw, total_dx))) return false;
    uint8_t* abase = reinterpret_cast<uint8_t*>(vk.ptr_a());
    uint8_t* cbase = reinterpret_cast<uint8_t*>(vk.ptr_c());
    for (int32_t i = 0; i < count; ++i) std::memcpy(abase + off_a[i], dys[i], len_a[i]);
    std::memcpy(vk.ptr_b(), x_eff, bytes_xe);
    for (int32_t i = 0; i < count; ++i) std::memcpy(cbase + off_dw[i], lps[i]->weight.g.data(), len_dw[i]);
    vk.begin_batch();
    for (int32_t i = 0; i < count; ++i) {
        vk.enqueue_gemm({-1, off_a[i], len_a[i], -2, 0, bytes_xe, off_dw[i], len_dw[i],
                         static_cast<uint32_t>(lps[i]->out_dim), static_cast<uint32_t>(K), static_cast<uint32_t>(M),
                         true, false, 1.0f});
    }
    if (!vk.submit_and_wait()) return false;
    for (int32_t i = 0; i < count; ++i) std::memcpy(lps[i]->weight.g.data(), cbase + off_dw[i], len_dw[i]);

    // Second fence: compute all dX_i into disjoint slices of buf_c_, then sum on CPU.
    vk.begin_batch();
    for (int32_t i = 0; i < count; ++i) {
        vk.enqueue_gemm({-1, off_a[i], len_a[i], lps[i]->vk_w_id, 0, len_dw[i], off_dx[i], bytes_xe,
                         static_cast<uint32_t>(M), static_cast<uint32_t>(K), static_cast<uint32_t>(lps[i]->out_dim),
                         false, false, 0.0f});
    }
    if (!vk.submit_and_wait()) return false;
    const size_t n_xe = static_cast<size_t>(M) * K;
    const float* d0 = reinterpret_cast<const float*>(cbase + off_dx[0]);
    std::memcpy(dx_sum, d0, bytes_xe);
    for (int32_t i = 1; i < count; ++i) {
        const float* di = reinterpret_cast<const float*>(cbase + off_dx[i]);
        LinearParam::axpy_f32(dx_sum, di, 1.0f, static_cast<int32_t>(n_xe));
    }
    return true;
}

struct VkBlockCache {
    int32_t B = 0, T = 0, pos_offset = 0, prefix_len = 0;
    std::vector<float> x_in, xn1, inv_rms1, q, k, v, alpha, q_rope, k_rope, probs, S_hist;
    std::vector<float> attn_out, o_proj, x_mid, xn2, inv_rms2, f_gate, f_up, f_act, down;
    std::vector<float> xe_qkv, xe_o, xe_ff, xe_down;
};

struct VkTrainWorkspace {
    std::vector<VkBlockCache> pre_c, coda_c;
    std::vector<std::vector<VkBlockCache>> core_a_c, core_b_c;
    std::vector<std::vector<std::vector<float>>> dS_a, dK_a, dV_a;
};

static bool vk_block_fwd(VkGemm& vk, ThreadPool& pool, const TrainBlock& blk, const ModelConfig& cfg,
                         const float* x_in, int32_t B, int32_t T, int32_t pos_offset,
                         const float* S_init, const float* k_prefix, const float* v_prefix, int32_t prefix_len,
                         float* x_out, VkBlockCache& c, bool use_ste, int32_t bidir_prefix, bool force_vk) {
    const int32_t BT = B * T;
    const int32_t D = blk.d_model, H = blk.n_heads, Hd = blk.head_dim, kv_dim = blk.kv_dim, F = blk.d_ff;
    c.B = B; c.T = T; c.pos_offset = pos_offset; c.prefix_len = prefix_len;
    c.x_in.assign(x_in, x_in + static_cast<size_t>(BT) * D);
    c.xn1.resize(static_cast<size_t>(BT) * D);
    c.inv_rms1.resize(BT);
    rmsnorm_fwd(c.x_in.data(), blk.norm_attn.w.data(), c.xn1.data(), c.inv_rms1.data(), BT, D, cfg.rms_eps);

    c.q.resize(static_cast<size_t>(BT) * D);
    c.k.resize(static_cast<size_t>(BT) * kv_dim);
    c.v.resize(static_cast<size_t>(BT) * kv_dim);
    LinearParam::quantize_x(c.xn1.data(), BT, D, c.xe_qkv, use_ste);
    if (!blk.is_gqa) {
        c.alpha.resize(static_cast<size_t>(BT) * D);
        const LinearParam* lps[4] = {&blk.w_q, &blk.w_k, &blk.w_v, &blk.w_gate_alpha};
        float* outs[4] = {c.q.data(), c.k.data(), c.v.data(), c.alpha.data()};
        if (!vk_multi_linear_fwd(vk, pool, c.xe_qkv.data(), BT, D, lps, outs, 4, use_ste, force_vk)) return false;
    } else {
        const LinearParam* lps[3] = {&blk.w_q, &blk.w_k, &blk.w_v};
        float* outs[3] = {c.q.data(), c.k.data(), c.v.data()};
        if (!vk_multi_linear_fwd(vk, pool, c.xe_qkv.data(), BT, D, lps, outs, 3, use_ste, force_vk)) return false;
    }

    c.attn_out.assign(static_cast<size_t>(BT) * D, 0.0f);
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(Hd));
    if (!blk.is_gqa) {
        const size_t hd2 = static_cast<size_t>(Hd) * Hd;
        const size_t s_per_b = static_cast<size_t>(T + 1) * H * hd2;
        c.S_hist.resize(static_cast<size_t>(B) * s_per_b); // Reuse without full-buffer zeroing!
        pool.run([&](int tid, int nt) {
            int32_t total = B * H;
            int32_t i0 = (total * tid) / nt, i1 = (total * (tid + 1)) / nt;
            for (int32_t bh = i0; bh < i1; ++bh) {
                int32_t b = bh / H, h = bh % H;
                float* s_base = c.S_hist.data() + static_cast<size_t>(b) * s_per_b;
                if (S_init) {
                    std::memcpy(s_base + static_cast<size_t>(h) * hd2,
                                S_init + (static_cast<size_t>(b) * H + h) * hd2, hd2 * sizeof(float));
                } else {
                    std::memset(s_base + static_cast<size_t>(h) * hd2, 0, hd2 * sizeof(float));
                }
                for (int32_t t = 0; t < T; ++t) {
                    int32_t row = b * T + t;
                    gla_step_fwd_head(s_base + (static_cast<size_t>(t) * H + h) * hd2,
                                      s_base + (static_cast<size_t>(t + 1) * H + h) * hd2,
                                      c.q.data() + static_cast<size_t>(row) * D + h * Hd,
                                      c.k.data() + static_cast<size_t>(row) * D + h * Hd,
                                      c.v.data() + static_cast<size_t>(row) * D + h * Hd,
                                      c.alpha.data() + static_cast<size_t>(row) * D + h * Hd,
                                      c.attn_out.data() + static_cast<size_t>(row) * D + h * Hd,
                                      Hd, inv_sqrt_hd);
                }
            }
        });
    } else {
        c.q_rope = c.q;
        c.k_rope = c.k;
        const int32_t kv_mul = H / blk.n_kv_heads;
        const int32_t W = prefix_len + T;
        c.probs.assign(static_cast<size_t>(B) * T * H * W, 0.0f);
        pool.run([&](int tid, int nt) {
            int32_t b0 = (B * tid) / nt, b1 = (B * (tid + 1)) / nt;
            std::vector<float> scores(W);
            for (int32_t b = b0; b < b1; ++b) {
                for (int32_t t = 0; t < T; ++t) {
                    int32_t row = b * T + t;
                    apply_rope_dir(c.q_rope.data() + static_cast<size_t>(row) * D, H, Hd, pos_offset + t, cfg.rope_theta, 1.0f);
                    apply_rope_dir(c.k_rope.data() + static_cast<size_t>(row) * kv_dim, blk.n_kv_heads, Hd, pos_offset + t, cfg.rope_theta, 1.0f);
                }
                const float* kp_b = k_prefix ? (k_prefix + static_cast<size_t>(b) * prefix_len * kv_dim) : nullptr;
                const float* vp_b = v_prefix ? (v_prefix + static_cast<size_t>(b) * prefix_len * kv_dim) : nullptr;
                for (int32_t h = 0; h < H; ++h) {
                    int32_t kvh = h / kv_mul;
                    for (int32_t t = 0; t < T; ++t) {
                        int32_t row = b * T + t;
                        int32_t abs_t = prefix_len + t;
                        int32_t j_end = (bidir_prefix > 0 && abs_t < bidir_prefix)
                                            ? std::min(W - 1, bidir_prefix - 1) : abs_t;
                        int32_t j0 = std::max(0, j_end - cfg.window_size + 1);
                        const float* qh = c.q_rope.data() + static_cast<size_t>(row) * D + h * Hd;
                        float max_s = -1e30f;
                        for (int32_t j = j0; j <= j_end; ++j) {
                            const float* kj = (j < prefix_len)
                                                  ? (kp_b + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                                  : (c.k_rope.data() + static_cast<size_t>(b * T + (j - prefix_len)) * kv_dim + kvh * Hd);
                            float s = LinearParam::dot_f32(qh, kj, Hd) * inv_sqrt_hd;
                            scores[j] = s;
                            if (s > max_s) max_s = s;
                        }
                        float sum_e = 0.0f;
                        for (int32_t j = j0; j <= j_end; ++j) {
                            float e = fast_exp_scalar(scores[j] - max_s);
                            scores[j] = e; sum_e += e;
                        }
                        float inv_e = 1.0f / (sum_e + 1e-9f);
                        float* pr = c.probs.data() + (static_cast<size_t>(row) * H + h) * W;
                        float* oh = c.attn_out.data() + static_cast<size_t>(row) * D + h * Hd;
                        for (int32_t j = j0; j <= j_end; ++j) {
                            float p = scores[j] * inv_e;
                            pr[j] = p;
                            const float* vj = (j < prefix_len)
                                                  ? (vp_b + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                                  : (c.v.data() + static_cast<size_t>(b * T + (j - prefix_len)) * kv_dim + kvh * Hd);
                            LinearParam::axpy_f32(oh, vj, p, Hd);
                        }
                    }
                }
            }
        });
    }

    c.o_proj.resize(static_cast<size_t>(BT) * D);
    if (!vk_linear_fwd(vk, pool, blk.w_o, c.attn_out.data(), BT, c.o_proj.data(), use_ste, c.xe_o, force_vk)) return false;
    c.x_mid.resize(static_cast<size_t>(BT) * D);
    for (size_t i = 0; i < c.x_mid.size(); ++i) c.x_mid[i] = c.x_in[i] + c.o_proj[i];

    c.xn2.resize(static_cast<size_t>(BT) * D);
    c.inv_rms2.resize(BT);
    rmsnorm_fwd(c.x_mid.data(), blk.norm_ffn.w.data(), c.xn2.data(), c.inv_rms2.data(), BT, D, cfg.rms_eps);

    c.f_gate.resize(static_cast<size_t>(BT) * F);
    c.f_up.resize(static_cast<size_t>(BT) * F);
    LinearParam::quantize_x(c.xn2.data(), BT, D, c.xe_ff, use_ste);
    {
        const LinearParam* lps[2] = {&blk.w_ff_gate, &blk.w_ff_up};
        float* outs[2] = {c.f_gate.data(), c.f_up.data()};
        if (!vk_multi_linear_fwd(vk, pool, c.xe_ff.data(), BT, D, lps, outs, 2, use_ste, force_vk)) return false;
    }
    c.f_act.resize(static_cast<size_t>(BT) * F);
    std::memcpy(c.f_act.data(), c.f_gate.data(), c.f_act.size() * sizeof(float));
    swiglu_inplace(c.f_act.data(), c.f_up.data(), c.f_act.size());

    c.down.resize(static_cast<size_t>(BT) * D);
    if (!vk_linear_fwd(vk, pool, blk.w_ff_down, c.f_act.data(), BT, c.down.data(), use_ste, c.xe_down, force_vk)) return false;
    for (size_t i = 0; i < c.down.size(); ++i) x_out[i] = c.x_mid[i] + c.down[i];
    return true;
}

static bool vk_block_bwd(VkGemm& vk, ThreadPool& pool, TrainBlock& blk, const ModelConfig& cfg,
                         const VkBlockCache& c, const float* dy_out,
                         const float* dS_final, float* dS_init_out,
                         const float* k_prefix, const float* v_prefix,
                         float* dk_prefix_out, float* dv_prefix_out,
                         const float* dk_extra, const float* dv_extra,
                         float* dx_in, bool use_ste, int32_t bidir_prefix, bool force_vk) {
    const int32_t B = c.B, T = c.T, BT = B * T;
    const int32_t D = blk.d_model, H = blk.n_heads, Hd = blk.head_dim, kv_dim = blk.kv_dim, F = blk.d_ff;
    const size_t BTD = static_cast<size_t>(BT) * D;
    const size_t BTF = static_cast<size_t>(BT) * F;

    std::vector<float> dx_mid(dy_out, dy_out + BTD);
    std::vector<float> d_fact(BTF, 0.0f);
    if (!vk_linear_bwd(vk, pool, blk.w_ff_down, c.xe_down.data(), dy_out, BT, d_fact.data(), 0.0f, use_ste, force_vk)) return false;
    std::vector<float> d_fgate(BTF), d_fup(BTF);
    for (size_t i = 0; i < BTF; ++i) {
        float g = c.f_gate[i], u = c.f_up[i], s = sigmoid(g);
        d_fup[i] = d_fact[i] * (g * s);
        d_fgate[i] = d_fact[i] * u * s * (1.0f + g * (1.0f - s));
    }
    std::vector<float> d_xn2(BTD, 0.0f);
    {
        LinearParam* lps[2] = {&blk.w_ff_gate, &blk.w_ff_up};
        const float* dys[2] = {d_fgate.data(), d_fup.data()};
        if (!vk_multi_linear_bwd(vk, pool, c.xe_ff.data(), BT, D, lps, dys, 2, d_xn2.data(), use_ste, force_vk)) return false;
    }
    rmsnorm_bwd(c.x_mid.data(), blk.norm_ffn.w.data(), c.inv_rms2.data(), d_xn2.data(),
                blk.norm_ffn.g.data(), dx_mid.data(), BT, D);

    std::vector<float> d_attn(BTD, 0.0f);
    if (!vk_linear_bwd(vk, pool, blk.w_o, c.xe_o.data(), dx_mid.data(), BT, d_attn.data(), 0.0f, use_ste, force_vk)) return false;

    std::vector<float> dq(BTD, 0.0f), dk(static_cast<size_t>(BT) * kv_dim, 0.0f), dv(static_cast<size_t>(BT) * kv_dim, 0.0f);
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(Hd));
    std::vector<float> d_xn1(BTD, 0.0f);

    if (!blk.is_gqa) {
        std::vector<float> dalpha(BTD, 0.0f);
        const size_t hd2 = static_cast<size_t>(Hd) * Hd;
        const size_t s_per_b = static_cast<size_t>(T + 1) * H * hd2;
        pool.run([&](int tid, int nt) {
            int32_t total = B * H;
            int32_t i0 = (total * tid) / nt, i1 = (total * (tid + 1)) / nt;
            std::vector<float> dS(hd2, 0.0f);
            for (int32_t bh = i0; bh < i1; ++bh) {
                int32_t b = bh / H, h = bh % H;
                if (dS_final) std::memcpy(dS.data(), dS_final + (static_cast<size_t>(b) * H + h) * hd2, hd2 * sizeof(float));
                else std::fill(dS.begin(), dS.end(), 0.0f);
                const float* s_base = c.S_hist.data() + static_cast<size_t>(b) * s_per_b;
                for (int32_t t = T - 1; t >= 0; --t) {
                    int32_t row = b * T + t;
                    const float* S_prev = s_base + (static_cast<size_t>(t) * H + h) * hd2;
                    const float* S_cur  = s_base + (static_cast<size_t>(t + 1) * H + h) * hd2;
                    const float* qh = c.q.data() + static_cast<size_t>(row) * D + h * Hd;
                    const float* kh = c.k.data() + static_cast<size_t>(row) * D + h * Hd;
                    const float* vh = c.v.data() + static_cast<size_t>(row) * D + h * Hd;
                    const float* ah = c.alpha.data() + static_cast<size_t>(row) * D + h * Hd;
                    const float* doh = d_attn.data() + static_cast<size_t>(row) * D + h * Hd;
                    float* dqh = dq.data() + static_cast<size_t>(row) * D + h * Hd;
                    float* dkh = dk.data() + static_cast<size_t>(row) * D + h * Hd;
                    float* dvh = dv.data() + static_cast<size_t>(row) * D + h * Hd;
                    float* dah = dalpha.data() + static_cast<size_t>(row) * D + h * Hd;
                    gla_step_bwd_head(S_prev, S_cur, dS.data(),
                                      qh, kh, vh, ah, doh, dqh, dkh, dvh, dah, Hd, inv_sqrt_hd);
                }
                if (dS_init_out) {
                    LinearParam::axpy_f32(dS_init_out + (static_cast<size_t>(b) * H + h) * hd2,
                                          dS.data(), 1.0f, static_cast<int32_t>(hd2));
                }
            }
        });
        LinearParam* lps[4] = {&blk.w_q, &blk.w_k, &blk.w_v, &blk.w_gate_alpha};
        const float* dys[4] = {dq.data(), dk.data(), dv.data(), dalpha.data()};
        if (!vk_multi_linear_bwd(vk, pool, c.xe_qkv.data(), BT, D, lps, dys, 4, d_xn1.data(), use_ste, force_vk)) return false;
    } else {
        const int32_t kv_mul = H / blk.n_kv_heads;
        const int32_t prefix_len = c.prefix_len;
        const int32_t W = prefix_len + T;
        std::vector<float> dq_rope(BTD, 0.0f);
        pool.run([&](int tid, int nt) {
            int32_t b0 = (B * tid) / nt, b1 = (B * (tid + 1)) / nt;
            std::vector<float> dp(W);
            for (int32_t b = b0; b < b1; ++b) {
                const float* kp_b = k_prefix ? (k_prefix + static_cast<size_t>(b) * prefix_len * kv_dim) : nullptr;
                const float* vp_b = v_prefix ? (v_prefix + static_cast<size_t>(b) * prefix_len * kv_dim) : nullptr;
                float* dkp_b = dk_prefix_out ? (dk_prefix_out + static_cast<size_t>(b) * prefix_len * kv_dim) : nullptr;
                float* dvp_b = dv_prefix_out ? (dv_prefix_out + static_cast<size_t>(b) * prefix_len * kv_dim) : nullptr;
                for (int32_t kvh = 0; kvh < blk.n_kv_heads; ++kvh) {
                    for (int32_t g = 0; g < kv_mul; ++g) {
                        int32_t h = kvh * kv_mul + g;
                        for (int32_t t = 0; t < T; ++t) {
                            int32_t row = b * T + t;
                            int32_t abs_t = prefix_len + t;
                            int32_t j_end = (bidir_prefix > 0 && abs_t < bidir_prefix)
                                                ? std::min(W - 1, bidir_prefix - 1) : abs_t;
                            int32_t j0 = std::max(0, j_end - cfg.window_size + 1);
                            const float* pr = c.probs.data() + (static_cast<size_t>(row) * H + h) * W;
                            const float* doh = d_attn.data() + static_cast<size_t>(row) * D + h * Hd;
                            float dot_p_dp = 0.0f;
                            for (int32_t j = j0; j <= j_end; ++j) {
                                const float* vj = (j < prefix_len)
                                                      ? (vp_b + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                                      : (c.v.data() + static_cast<size_t>(b * T + (j - prefix_len)) * kv_dim + kvh * Hd);
                                float* dvj = (j < prefix_len)
                                                 ? (dvp_b + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                                 : (dv.data() + static_cast<size_t>(b * T + (j - prefix_len)) * kv_dim + kvh * Hd);
                                LinearParam::axpy_f32(dvj, doh, pr[j], Hd);
                                float d = LinearParam::dot_f32(doh, vj, Hd);
                                dp[j] = d; dot_p_dp += pr[j] * d;
                            }
                            const float* qh = c.q_rope.data() + static_cast<size_t>(row) * D + h * Hd;
                            float* dqh = dq_rope.data() + static_cast<size_t>(row) * D + h * Hd;
                            for (int32_t j = j0; j <= j_end; ++j) {
                                float ds = pr[j] * (dp[j] - dot_p_dp) * inv_sqrt_hd;
                                const float* kj = (j < prefix_len)
                                                      ? (kp_b + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                                      : (c.k_rope.data() + static_cast<size_t>(b * T + (j - prefix_len)) * kv_dim + kvh * Hd);
                                float* dkj = (j < prefix_len)
                                                 ? (dkp_b + static_cast<size_t>(j) * kv_dim + kvh * Hd)
                                                 : (dk.data() + static_cast<size_t>(b * T + (j - prefix_len)) * kv_dim + kvh * Hd);
                                LinearParam::axpy_f32(dqh, kj, ds, Hd);
                                LinearParam::axpy_f32(dkj, qh, ds, Hd);
                            }
                        }
                    }
                }
                if (dk_extra) LinearParam::axpy_f32(dk.data() + static_cast<size_t>(b) * T * kv_dim,
                                                    dk_extra + static_cast<size_t>(b) * T * kv_dim, 1.0f, T * kv_dim);
                if (dv_extra) LinearParam::axpy_f32(dv.data() + static_cast<size_t>(b) * T * kv_dim,
                                                    dv_extra + static_cast<size_t>(b) * T * kv_dim, 1.0f, T * kv_dim);
                for (int32_t t = 0; t < T; ++t) {
                    int32_t row = b * T + t;
                    apply_rope_dir(dq_rope.data() + static_cast<size_t>(row) * D, H, Hd, c.pos_offset + t, cfg.rope_theta, -1.0f);
                    apply_rope_dir(dk.data() + static_cast<size_t>(row) * kv_dim, blk.n_kv_heads, Hd, c.pos_offset + t, cfg.rope_theta, -1.0f);
                }
            }
        });
        LinearParam* lps[3] = {&blk.w_q, &blk.w_k, &blk.w_v};
        const float* dys[3] = {dq_rope.data(), dk.data(), dv.data()};
        if (!vk_multi_linear_bwd(vk, pool, c.xe_qkv.data(), BT, D, lps, dys, 3, d_xn1.data(), use_ste, force_vk)) return false;
    }
    std::memcpy(dx_in, dx_mid.data(), BTD * sizeof(float));
    rmsnorm_bwd(c.x_in.data(), blk.norm_attn.w.data(), c.inv_rms1.data(), d_xn1.data(),
                blk.norm_attn.g.data(), dx_in, BT, D);
    return true;
}

static bool forward_backward_batch_vk(VkGemm& vk, VkTrainWorkspace& ws, ThreadPool& pool, TrainModel& model,
                                      const std::vector<const uint16_t*>& tok_ptrs,
                                      const std::vector<uint8_t>& drop_cand,
                                      const std::vector<float>& sample_weights,
                                      const std::vector<std::vector<uint16_t>>& legal_lists,
                                      const std::vector<int32_t>& r_thinks,
                                      int32_t seq_len, int32_t out_start, int32_t out_end,
                                      int32_t pv_pos, int32_t move_tgt_idx, int32_t phase_split,
                                      int32_t r_prefill, bool use_ste, float label_smooth,
                                      int32_t bidir_prefix, float& total_loss_out, bool force_vk = false) {
    const int32_t B = static_cast<int32_t>(tok_ptrs.size());
    const int32_t T = seq_len - 1;
    const int32_t BT = B * T;
    const auto& cfg = model.cfg;
    const int32_t D = cfg.d_model, V = cfg.vocab_size;
    const int32_t T_a = std::min(T, phase_split);
    const int32_t T_b = T - T_a;
    const int32_t Ra = std::max(1, std::min(cfg.max_loops, r_prefill));
    const float scale_a = 1.0f / std::sqrt(static_cast<float>(Ra));
    const size_t s_elems = static_cast<size_t>(cfg.n_heads) * cfg.head_dim() * cfg.head_dim();
    const int32_t bp = model.is_gen2 ? bidir_prefix : 0;

    std::vector<int32_t> Rbs(B);
    int32_t max_Rb = 0;
    for (int32_t b = 0; b < B; ++b) {
        Rbs[b] = std::max(1, std::min(cfg.max_loops, r_thinks[b]));
        max_Rb = std::max(max_Rb, Rbs[b]);
    }

    std::vector<uint16_t> in_toks(static_cast<size_t>(BT));
    std::vector<float> x(static_cast<size_t>(BT) * D);
    for (int32_t b = 0; b < B; ++b) {
        for (int32_t t = 0; t < T; ++t) {
            uint16_t id = tok_ptrs[b][t];
            if (drop_cand[b] && seq_len > tok::CAND2_TGT_IDX && (t == tok::CAND1_TGT_IDX || t == tok::CAND2_TGT_IDX)) {
                id = tok::PAD;
            }
            id = std::min<uint16_t>(id, uint16_t(V - 1));
            in_toks[static_cast<size_t>(b) * T + t] = id;
            float* dst = x.data() + static_cast<size_t>(b * T + t) * D;
            std::memcpy(dst, model.embed.w.data() + static_cast<size_t>(id) * D, D * sizeof(float));
            if (model.is_gen2 && t < 64) {
                const float* re = model.rank_emb.w.data() + static_cast<size_t>(t >> 3) * D;
                const float* fe = model.file_emb.w.data() + static_cast<size_t>(t & 7) * D;
                for (int32_t d = 0; d < D; ++d) dst[d] += re[d] + fe[d];
            }
        }
    }

    // Prelude [B*T, D] (reuses ws.pre_c to avoid S_hist mmap/munmap page faults)
    ws.pre_c.resize(cfg.prelude_layers);
    for (int32_t i = 0; i < cfg.prelude_layers; ++i) {
        std::vector<float> xn(static_cast<size_t>(BT) * D);
        if (!vk_block_fwd(vk, pool, model.prelude[i], cfg, x.data(), B, T, 0, nullptr, nullptr, nullptr, 0, xn.data(), ws.pre_c[i], use_ste, bp, force_vk)) return false;
        x.swap(xn);
    }
    std::vector<float> e_anchor = x, inj(static_cast<size_t>(BT) * D), xe_inj;
    if (!vk_linear_fwd(vk, pool, model.w_inject, e_anchor.data(), BT, inj.data(), use_ste, xe_inj, force_vk)) return false;

    // Phase A [B, T_a, D] at fixed Ra
    const size_t TaD = static_cast<size_t>(T_a) * D;
    const size_t TbD = static_cast<size_t>(T_b) * D;
    std::vector<float> xa(static_cast<size_t>(B) * TaD), inj_a(static_cast<size_t>(B) * TaD);
    for (int32_t b = 0; b < B; ++b) {
        std::memcpy(xa.data() + static_cast<size_t>(b) * TaD, x.data() + static_cast<size_t>(b) * T * D, TaD * sizeof(float));
        std::memcpy(inj_a.data() + static_cast<size_t>(b) * TaD, inj.data() + static_cast<size_t>(b) * T * D, TaD * sizeof(float));
    }
    ws.core_a_c.resize(Ra);
    for (int32_t r = 0; r < Ra; ++r) {
        ws.core_a_c[r].resize(cfg.core_layers);
        for (size_t i = 0; i < xa.size(); ++i) xa[i] += scale_a * inj_a[i];
        for (int32_t i = 0; i < cfg.core_layers; ++i) {
            std::vector<float> xna(xa.size());
            if (!vk_block_fwd(vk, pool, model.core[i], cfg, xa.data(), B, T_a, 0, nullptr, nullptr, nullptr, 0, xna.data(), ws.core_a_c[r][i], use_ste, bp, force_vk)) return false;
            xa.swap(xna);
        }
    }
    for (int32_t b = 0; b < B; ++b) {
        std::memcpy(x.data() + static_cast<size_t>(b) * T * D, xa.data() + static_cast<size_t>(b) * TaD, TaD * sizeof(float));
    }

    // Phase B [B_active, T_b, D] per loop r (only runs samples with Rbs[b] > r)
    std::vector<std::vector<int32_t>> active_b(max_Rb);
    if (static_cast<int32_t>(ws.core_b_c.size()) < max_Rb) ws.core_b_c.resize(max_Rb);
    if (T_b > 0) {
        std::vector<std::vector<float>> xb_state(B);
        for (int32_t b = 0; b < B; ++b) {
            const float* src = x.data() + static_cast<size_t>(b) * T * D + TaD;
            xb_state[b].assign(src, src + TbD);
        }
        for (int32_t r = 0; r < max_Rb; ++r) {
            ws.core_b_c[r].resize(cfg.core_layers);
            for (int32_t b = 0; b < B; ++b) if (Rbs[b] > r) active_b[r].push_back(b);
            int32_t Ba = static_cast<int32_t>(active_b[r].size());
            if (Ba == 0) continue;
            int32_t src_r = std::min(r, Ra - 1);
            std::vector<float> xb(static_cast<size_t>(Ba) * TbD);
            for (int32_t ai = 0; ai < Ba; ++ai) {
                int32_t b = active_b[r][ai];
                float sb = 1.0f / std::sqrt(static_cast<float>(Rbs[b]));
                const float* inb = inj.data() + static_cast<size_t>(b) * T * D + TaD;
                float* dst = xb.data() + static_cast<size_t>(ai) * TbD;
                for (size_t i = 0; i < TbD; ++i) dst[i] = xb_state[b][i] + sb * inb[i];
            }
            for (int32_t i = 0; i < cfg.core_layers; ++i) {
                const VkBlockCache& pc = ws.core_a_c[src_r][i];
                std::vector<float> s_pack, kp_pack, vp_pack;
                const float* sp = nullptr;
                const float* kp = nullptr;
                const float* vp = nullptr;
                if (!model.core[i].is_gqa) {
                    s_pack.resize(static_cast<size_t>(Ba) * s_elems);
                    size_t s_per_b = static_cast<size_t>(T_a + 1) * s_elems;
                    for (int32_t ai = 0; ai < Ba; ++ai) {
                        int32_t b = active_b[r][ai];
                        std::memcpy(s_pack.data() + static_cast<size_t>(ai) * s_elems,
                                    pc.S_hist.data() + static_cast<size_t>(b) * s_per_b + static_cast<size_t>(T_a) * s_elems,
                                    s_elems * sizeof(float));
                    }
                    sp = s_pack.data();
                } else {
                    size_t kv_sz = static_cast<size_t>(T_a) * model.core[i].kv_dim;
                    kp_pack.resize(static_cast<size_t>(Ba) * kv_sz);
                    vp_pack.resize(static_cast<size_t>(Ba) * kv_sz);
                    for (int32_t ai = 0; ai < Ba; ++ai) {
                        int32_t b = active_b[r][ai];
                        std::memcpy(kp_pack.data() + static_cast<size_t>(ai) * kv_sz, pc.k_rope.data() + static_cast<size_t>(b) * kv_sz, kv_sz * sizeof(float));
                        std::memcpy(vp_pack.data() + static_cast<size_t>(ai) * kv_sz, pc.v.data() + static_cast<size_t>(b) * kv_sz, kv_sz * sizeof(float));
                    }
                    kp = kp_pack.data(); vp = vp_pack.data();
                }
                std::vector<float> xnb(xb.size());
                if (!vk_block_fwd(vk, pool, model.core[i], cfg, xb.data(), Ba, T_b, T_a, sp, kp, vp, T_a, xnb.data(), ws.core_b_c[r][i], use_ste, bp, force_vk)) return false;
                xb.swap(xnb);
            }
            for (int32_t ai = 0; ai < Ba; ++ai) {
                int32_t b = active_b[r][ai];
                std::memcpy(xb_state[b].data(), xb.data() + static_cast<size_t>(ai) * TbD, TbD * sizeof(float));
            }
        }
        for (int32_t b = 0; b < B; ++b) {
            std::memcpy(x.data() + static_cast<size_t>(b) * T * D + TaD, xb_state[b].data(), TbD * sizeof(float));
        }
    }

    // Coda [B*T, D] + Final RMSNorm
    ws.coda_c.resize(cfg.coda_layers);
    for (int32_t i = 0; i < cfg.coda_layers; ++i) {
        std::vector<float> xn(static_cast<size_t>(BT) * D);
        if (!vk_block_fwd(vk, pool, model.coda[i], cfg, x.data(), B, T, 0, nullptr, nullptr, nullptr, 0, xn.data(), ws.coda_c[i], use_ste, bp, force_vk)) return false;
        x.swap(xn);
    }
    std::vector<float> h_final(static_cast<size_t>(BT) * D), inv_rms_f(BT);
    rmsnorm_fwd(x.data(), model.final_norm.w.data(), h_final.data(), inv_rms_f.data(), BT, D, cfg.rms_eps);

    // Loss + batched Vulkan lm_head on unmasked tokens + CPU legal-masked CE on root moves
    std::vector<float> dh_final(static_cast<size_t>(BT) * D, 0.0f);
    float total_loss = 0.0f;
    struct UnmaskedItem { int32_t h_row; uint16_t tgt; float weight, ls; };
    std::vector<UnmaskedItem> um_main;
    um_main.reserve(static_cast<size_t>(B) * 16);

    for (int32_t b = 0; b < B; ++b) {
        const uint16_t* toks = tok_ptrs[b];
        float s_w = sample_weights[b];
        float w_sum = 0.0f;
        for (int32_t tgt = out_start; tgt < out_end && tgt < seq_len; ++tgt) {
            if (toks[tgt] == tok::PAD) continue;
            w_sum += (seq_len == tok::SEQ_LEN) ? token_loss_weight(tgt, move_tgt_idx)
                                               : ((tgt == move_tgt_idx) ? 2.0f : 1.0f);
        }
        float inv_w = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;
        const auto& llist = legal_lists[b];
        for (int32_t tgt = out_start; tgt < out_end && tgt < seq_len; ++tgt) {
            int32_t t = tgt - 1;
            if (t < 0 || t >= T || toks[tgt] == tok::PAD) continue;
            float base_w = (seq_len == tok::SEQ_LEN) ? token_loss_weight(tgt, move_tgt_idx)
                                                     : ((tgt == move_tgt_idx) ? 2.0f : 1.0f);
            float wt = base_w * inv_w * s_w;
            float ls = (seq_len == tok::SEQ_LEN && is_move_target_idx(tgt, move_tgt_idx)) ? label_smooth : (seq_len != tok::SEQ_LEN ? label_smooth : 0.0f);
            int32_t h_row = b * T + t;
            bool use_mask = !llist.empty() &&
                            ((seq_len == tok::SEQ_LEN && is_root_move_target_idx(tgt, move_tgt_idx)) ||
                             (seq_len != tok::SEQ_LEN && tgt == move_tgt_idx));
            if (use_mask) {
                total_loss += model.ce_loss_and_grad_masked(pool, h_final.data() + static_cast<size_t>(h_row) * D,
                                                            toks[tgt], llist, wt,
                                                            dh_final.data() + static_cast<size_t>(h_row) * D, ls);
            } else {
                um_main.push_back({h_row, toks[tgt], wt, ls});
            }
        }
    }

    auto run_vk_ce_batch = [&](const std::vector<float>& H_rows, const std::vector<uint16_t>& tgts,
                               const std::vector<float>& wts, const std::vector<float>& lss,
                               std::vector<float>& dH_out) -> bool {
        int32_t R = static_cast<int32_t>(tgts.size());
        if (R == 0) return true;
        std::vector<float> logits(static_cast<size_t>(R) * V);
        if (!vk.gemm(R, V, D, H_rows.data(), false, model.embed.w.data(), true, logits.data(), 0.0f)) return false;
        std::vector<float> dlogits(static_cast<size_t>(R) * V, 0.0f);
        for (int32_t r = 0; r < R; ++r) {
            float* lr = logits.data() + static_cast<size_t>(r) * V;
            float* dlr = dlogits.data() + static_cast<size_t>(r) * V;
            float max_l = -1e30f;
            for (int32_t v = 0; v < V; ++v) if (lr[v] > max_l) max_l = lr[v];
            double sum_e = 0.0;
            for (int32_t v = 0; v < V; ++v) { float e = fast_exp_scalar(lr[v] - max_l); lr[v] = e; sum_e += e; }
            float inv_e = static_cast<float>(1.0 / (sum_e + 1e-12));
            uint16_t tgt = tgts[r];
            float wt = wts[r], ls = lss[r];
            if (ls > 0.0f) {
                float uni = ls / static_cast<float>(V);
                double sum_logp = 0.0;
                for (int32_t v = 0; v < V; ++v) sum_logp += std::log(std::max(1e-12f, lr[v] * inv_e));
                total_loss += -wt * ((1.0f - ls) * std::log(std::max(1e-12f, lr[tgt] * inv_e)) + uni * static_cast<float>(sum_logp));
                for (int32_t v = 0; v < V; ++v) dlr[v] = (lr[v] * inv_e - (uni + (v == tgt ? (1.0f - ls) : 0.0f))) * wt;
            } else {
                total_loss += -wt * std::log(std::max(1e-12f, lr[tgt] * inv_e));
                for (int32_t v = 0; v < V; ++v) dlr[v] = (lr[v] * inv_e - (v == tgt ? 1.0f : 0.0f)) * wt;
            }
        }
        dH_out.resize(static_cast<size_t>(R) * D);
        if (!vk.gemm(R, D, V, dlogits.data(), false, model.embed.w.data(), false, dH_out.data(), 0.0f)) return false;
        if (!vk.gemm(V, D, R, dlogits.data(), true, H_rows.data(), false, model.embed.g.data(), 1.0f)) return false;
        return true;
    };

    if (!um_main.empty()) {
        int32_t R = static_cast<int32_t>(um_main.size());
        std::vector<float> H_rows(static_cast<size_t>(R) * D), dH_rows;
        std::vector<uint16_t> tgts(R);
        std::vector<float> wts(R), lss(R);
        for (int32_t r = 0; r < R; ++r) {
            std::memcpy(H_rows.data() + static_cast<size_t>(r) * D, h_final.data() + static_cast<size_t>(um_main[r].h_row) * D, D * sizeof(float));
            tgts[r] = um_main[r].tgt; wts[r] = um_main[r].weight; lss[r] = um_main[r].ls;
        }
        if (!run_vk_ce_batch(H_rows, tgts, wts, lss, dH_rows)) return false;
        for (int32_t r = 0; r < R; ++r) {
            LinearParam::axpy_f32(dh_final.data() + static_cast<size_t>(um_main[r].h_row) * D, dH_rows.data() + static_cast<size_t>(r) * D, 1.0f, D);
        }
    }

    // Batched MTP heads
    if (pv_pos >= 0 && pv_pos < T && cfg.mtp_heads > 0) {
        std::vector<float> last_h(static_cast<size_t>(B) * D), d_last_h(static_cast<size_t>(B) * D, 0.0f);
        std::vector<float> mtp_w(B, 0.0f);
        for (int32_t b = 0; b < B; ++b) {
            std::memcpy(last_h.data() + static_cast<size_t>(b) * D, h_final.data() + static_cast<size_t>(b * T + pv_pos) * D, D * sizeof(float));
            int32_t mv = 0;
            for (int32_t m = 0; m < cfg.mtp_heads; ++m) {
                int32_t tgt = pv_pos + 2 + m;
                if (tgt < seq_len && tok_ptrs[b][tgt] != tok::PAD) ++mv;
            }
            if (mv > 0) mtp_w[b] = 0.3f * sample_weights[b] / static_cast<float>(mv);
        }
        for (int32_t m = 0; m < cfg.mtp_heads; ++m) {
            int32_t tgt_pos = pv_pos + 2 + m;
            std::vector<int32_t> mb;
            std::vector<float> hm_in, hm_out, xe_m, d_hm;
            std::vector<uint16_t> tgts;
            std::vector<float> wts, lss;
            for (int32_t b = 0; b < B; ++b) {
                if (tgt_pos < seq_len && tok_ptrs[b][tgt_pos] != tok::PAD && mtp_w[b] > 0.0f) {
                    mb.push_back(b);
                    const float* sr = last_h.data() + static_cast<size_t>(b) * D;
                    hm_in.insert(hm_in.end(), sr, sr + D);
                    tgts.push_back(tok_ptrs[b][tgt_pos]);
                    wts.push_back(mtp_w[b]);
                    lss.push_back(label_smooth);
                }
            }
            if (mb.empty()) continue;
            int32_t Bm = static_cast<int32_t>(mb.size());
            hm_out.resize(static_cast<size_t>(Bm) * D);
            if (!vk_linear_fwd(vk, pool, model.mtp_adapters[m], hm_in.data(), Bm, hm_out.data(), use_ste, xe_m, force_vk)) return false;
            if (!run_vk_ce_batch(hm_out, tgts, wts, lss, d_hm)) return false;
            std::vector<float> d_in(static_cast<size_t>(Bm) * D, 0.0f);
            if (!vk_linear_bwd(vk, pool, model.mtp_adapters[m], xe_m.data(), d_hm.data(), Bm, d_in.data(), 0.0f, use_ste, force_vk)) return false;
            for (int32_t mi = 0; mi < Bm; ++mi) {
                LinearParam::axpy_f32(d_last_h.data() + static_cast<size_t>(mb[mi]) * D, d_in.data() + static_cast<size_t>(mi) * D, 1.0f, D);
            }
        }
        for (int32_t b = 0; b < B; ++b) {
            LinearParam::axpy_f32(dh_final.data() + static_cast<size_t>(b * T + pv_pos) * D, d_last_h.data() + static_cast<size_t>(b) * D, 1.0f, D);
        }
    }

    // Backward: Final Norm -> Coda -> Phase B -> Phase A -> Inject -> Prelude -> Embed (+ rank/file)
    std::vector<float> dx(static_cast<size_t>(BT) * D, 0.0f);
    rmsnorm_bwd(x.data(), model.final_norm.w.data(), inv_rms_f.data(), dh_final.data(), model.final_norm.g.data(), dx.data(), BT, D);
    for (int32_t i = cfg.coda_layers - 1; i >= 0; --i) {
        std::vector<float> dprev(static_cast<size_t>(BT) * D, 0.0f);
        if (!vk_block_bwd(vk, pool, model.coda[i], cfg, ws.coda_c[i], dx.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dprev.data(), use_ste, bp, force_vk)) return false;
        dx.swap(dprev);
    }

    ws.dS_a.resize(Ra); ws.dK_a.resize(Ra); ws.dV_a.resize(Ra);
    for (int32_t r = 0; r < Ra; ++r) {
        ws.dS_a[r].resize(cfg.core_layers); ws.dK_a[r].resize(cfg.core_layers); ws.dV_a[r].resize(cfg.core_layers);
        for (int32_t i = 0; i < cfg.core_layers; ++i) {
            if (model.core[i].is_gqa) {
                size_t kv_sz = static_cast<size_t>(B) * T_a * model.core[i].kv_dim;
                ws.dK_a[r][i].assign(kv_sz, 0.0f);
                ws.dV_a[r][i].assign(kv_sz, 0.0f);
            } else {
                ws.dS_a[r][i].assign(static_cast<size_t>(B) * s_elems, 0.0f);
            }
        }
    }

    std::vector<float> dinj(static_cast<size_t>(BT) * D, 0.0f);
    if (T_b > 0) {
        std::vector<std::vector<float>> dxb_state(B);
        for (int32_t b = 0; b < B; ++b) {
            const float* src = dx.data() + static_cast<size_t>(b) * T * D + TaD;
            dxb_state[b].assign(src, src + TbD);
        }
        for (int32_t r = max_Rb - 1; r >= 0; --r) {
            int32_t Ba = static_cast<int32_t>(active_b[r].size());
            if (Ba == 0) continue;
            int32_t src_r = std::min(r, Ra - 1);
            std::vector<float> dxb(static_cast<size_t>(Ba) * TbD);
            for (int32_t ai = 0; ai < Ba; ++ai) {
                std::memcpy(dxb.data() + static_cast<size_t>(ai) * TbD, dxb_state[active_b[r][ai]].data(), TbD * sizeof(float));
            }
            for (int32_t i = cfg.core_layers - 1; i >= 0; --i) {
                const VkBlockCache& pc = ws.core_a_c[src_r][i];
                std::vector<float> dprev(dxb.size(), 0.0f);
                if (model.core[i].is_gqa) {
                    size_t kv_sz = static_cast<size_t>(T_a) * model.core[i].kv_dim;
                    std::vector<float> kp_pack(static_cast<size_t>(Ba) * kv_sz), vp_pack(static_cast<size_t>(Ba) * kv_sz);
                    std::vector<float> dkp_pack(static_cast<size_t>(Ba) * kv_sz, 0.0f), dvp_pack(static_cast<size_t>(Ba) * kv_sz, 0.0f);
                    for (int32_t ai = 0; ai < Ba; ++ai) {
                        int32_t b = active_b[r][ai];
                        std::memcpy(kp_pack.data() + static_cast<size_t>(ai) * kv_sz, pc.k_rope.data() + static_cast<size_t>(b) * kv_sz, kv_sz * sizeof(float));
                        std::memcpy(vp_pack.data() + static_cast<size_t>(ai) * kv_sz, pc.v.data() + static_cast<size_t>(b) * kv_sz, kv_sz * sizeof(float));
                    }
                    if (!vk_block_bwd(vk, pool, model.core[i], cfg, ws.core_b_c[r][i], dxb.data(),
                                      nullptr, nullptr, kp_pack.data(), vp_pack.data(), dkp_pack.data(), dvp_pack.data(),
                                      nullptr, nullptr, dprev.data(), use_ste, bp, force_vk)) return false;
                    for (int32_t ai = 0; ai < Ba; ++ai) {
                        int32_t b = active_b[r][ai];
                        LinearParam::axpy_f32(ws.dK_a[src_r][i].data() + static_cast<size_t>(b) * kv_sz, dkp_pack.data() + static_cast<size_t>(ai) * kv_sz, 1.0f, static_cast<int32_t>(kv_sz));
                        LinearParam::axpy_f32(ws.dV_a[src_r][i].data() + static_cast<size_t>(b) * kv_sz, dvp_pack.data() + static_cast<size_t>(ai) * kv_sz, 1.0f, static_cast<int32_t>(kv_sz));
                    }
                } else {
                    std::vector<float> ds_pack(static_cast<size_t>(Ba) * s_elems, 0.0f);
                    if (!vk_block_bwd(vk, pool, model.core[i], cfg, ws.core_b_c[r][i], dxb.data(),
                                      nullptr, ds_pack.data(), nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, dprev.data(), use_ste, bp, force_vk)) return false;
                    for (int32_t ai = 0; ai < Ba; ++ai) {
                        int32_t b = active_b[r][ai];
                        LinearParam::axpy_f32(ws.dS_a[src_r][i].data() + static_cast<size_t>(b) * s_elems, ds_pack.data() + static_cast<size_t>(ai) * s_elems, 1.0f, static_cast<int32_t>(s_elems));
                    }
                }
                dxb.swap(dprev);
            }
            for (int32_t ai = 0; ai < Ba; ++ai) {
                int32_t b = active_b[r][ai];
                float sb = 1.0f / std::sqrt(static_cast<float>(Rbs[b]));
                const float* src = dxb.data() + static_cast<size_t>(ai) * TbD;
                float* di = dinj.data() + static_cast<size_t>(b) * T * D + TaD;
                for (size_t i = 0; i < TbD; ++i) { di[i] += sb * src[i]; dxb_state[b][i] = src[i]; }
            }
        }
        for (int32_t b = 0; b < B; ++b) {
            std::memcpy(dx.data() + static_cast<size_t>(b) * T * D + TaD, dxb_state[b].data(), TbD * sizeof(float));
        }
    }

    std::vector<float> dxa(static_cast<size_t>(B) * TaD);
    for (int32_t b = 0; b < B; ++b) {
        std::memcpy(dxa.data() + static_cast<size_t>(b) * TaD, dx.data() + static_cast<size_t>(b) * T * D, TaD * sizeof(float));
    }
    for (int32_t r = Ra - 1; r >= 0; --r) {
        for (int32_t i = cfg.core_layers - 1; i >= 0; --i) {
            std::vector<float> dprev(dxa.size(), 0.0f);
            if (model.core[i].is_gqa) {
                if (!vk_block_bwd(vk, pool, model.core[i], cfg, ws.core_a_c[r][i], dxa.data(),
                                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                  ws.dK_a[r][i].data(), ws.dV_a[r][i].data(), dprev.data(), use_ste, bp, force_vk)) return false;
            } else {
                if (!vk_block_bwd(vk, pool, model.core[i], cfg, ws.core_a_c[r][i], dxa.data(),
                                  ws.dS_a[r][i].data(), nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, dprev.data(), use_ste, bp, force_vk)) return false;
            }
            dxa.swap(dprev);
        }
        for (int32_t b = 0; b < B; ++b) {
            float* di = dinj.data() + static_cast<size_t>(b) * T * D;
            const float* src = dxa.data() + static_cast<size_t>(b) * TaD;
            for (size_t i = 0; i < TaD; ++i) di[i] += scale_a * src[i];
        }
    }
    for (int32_t b = 0; b < B; ++b) {
        std::memcpy(dx.data() + static_cast<size_t>(b) * T * D, dxa.data() + static_cast<size_t>(b) * TaD, TaD * sizeof(float));
    }

    if (!vk_linear_bwd(vk, pool, model.w_inject, xe_inj.data(), dinj.data(), BT, dx.data(), 1.0f, use_ste, force_vk)) return false;
    for (int32_t i = cfg.prelude_layers - 1; i >= 0; --i) {
        std::vector<float> dprev(static_cast<size_t>(BT) * D, 0.0f);
        if (!vk_block_bwd(vk, pool, model.prelude[i], cfg, ws.pre_c[i], dx.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, dprev.data(), use_ste, bp, force_vk)) return false;
        dx.swap(dprev);
    }
    for (int32_t b = 0; b < B; ++b) {
        for (int32_t t = 0; t < T; ++t) {
            uint16_t id = in_toks[static_cast<size_t>(b) * T + t];
            const float* gsrc = dx.data() + static_cast<size_t>(b * T + t) * D;
            LinearParam::axpy_f32(model.embed.g.data() + static_cast<size_t>(id) * D, gsrc, 1.0f, D);
            if (model.is_gen2 && t < 64) {
                LinearParam::axpy_f32(model.rank_emb.g.data() + static_cast<size_t>(t >> 3) * D, gsrc, 1.0f, D);
                LinearParam::axpy_f32(model.file_emb.g.data() + static_cast<size_t>(t & 7) * D, gsrc, 1.0f, D);
            }
        }
    }
    total_loss_out = total_loss;
    return true;
}

static int run_grad_check_vk(float label_smooth = 0.0f, float tactical_boost = 1.0f) {
    VkGemm vk;
    std::string err;
    if (!vk.init(&err)) { std::cerr << "VkGemm init failed: " << err << "\n"; return 1; }
    std::cout << "Vulkan grad-check device: " << vk.device_name() << "\n";
    ThreadPool pool(1);
    ModelConfig cfg;
    cfg.vocab_size = 32; cfg.d_model = 16; cfg.d_ff = 32; cfg.n_heads = 2; cfg.n_kv_heads = 1;
    cfg.window_size = 8; cfg.prelude_layers = 1; cfg.core_layers = 2; cfg.coda_layers = 1;
    cfg.gqa_every = 2; cfg.mtp_heads = 3; cfg.max_loops = 4;

    TrainModel model;
    model.init(cfg, 7, true);
    VkTrainWorkspace ws;
    const uint16_t seq[14] = {1, 5, 8, 12, 3, 7, 10, 14, 19, 22, 25, 21, 2, 0};
    const std::vector<uint16_t> test_legal = {15, 19, 20, 21, 22, 25};
    auto ps = model.all_params();
    auto eval_loss = [&]() -> float {
        float l = 0.0f;
        for (auto* q : ps) q->zero_grad();
        model.refresh_linear_caches(false);
        model.upload_vk_weights(vk);
        if (!forward_backward_batch_vk(vk, ws, pool, model, {seq}, {0}, {tactical_boost}, {test_legal}, {4},
                                       14, 7, 13, 6, 11, 7, 2, false, label_smooth, 6, l, true)) {
            std::cerr << "forward_backward_batch_vk failed\n"; std::exit(1);
        }
        return l;
    };
    std::vector<std::pair<std::string, Param*>> checks = {
        {"embed", &model.embed}, {"rank_emb", &model.rank_emb}, {"file_emb", &model.file_emb},
        {"pre.w_q", &model.prelude[0].w_q.weight}, {"pre.w_alpha", &model.prelude[0].w_gate_alpha.weight},
        {"pre.w_ff_gate", &model.prelude[0].w_ff_gate.weight}, {"pre.norm_attn", &model.prelude[0].norm_attn},
        {"core0.gla.w_k", &model.core[0].w_k.weight}, {"core1.gqa.w_q", &model.core[1].w_q.weight},
        {"core1.gqa.w_k", &model.core[1].w_k.weight}, {"core1.gqa.w_v", &model.core[1].w_v.weight},
        {"core1.gqa.w_o", &model.core[1].w_o.weight}, {"core1.norm_ffn", &model.core[1].norm_ffn},
        {"w_inject", &model.w_inject.weight}, {"coda.w_ff_down", &model.coda[0].w_ff_down.weight},
        {"final_norm", &model.final_norm}, {"mtp0", &model.mtp_adapters[0].weight}, {"mtp2", &model.mtp_adapters[2].weight},
    };
    float worst_rel = 0.0f;
    bool all_ok = true;
    for (auto& [name, p] : checks) {
        const float eps = (name == "embed" || name == "rank_emb" || name == "file_emb") ? 2e-3f : 1e-2f;
        eval_loss();
        std::vector<float> saved_g = p->g;
        size_t idxs[3] = {0, p->w.size() / 2, p->w.size() - 1};
        if (name == "embed") { idxs[0] = seq[1] * 16 + 3; idxs[1] = seq[8] * 16 + 5; idxs[2] = seq[11] * 16 + 7; }
        else if (name == "rank_emb") { idxs[0] = 0; idxs[1] = 16 + 5; idxs[2] = 15; }
        else if (name == "file_emb") { idxs[0] = 0; idxs[1] = 3 * 16 + 7; idxs[2] = 6 * 16 + 15; }
        float max_rel = 0.0f;
        bool ok = true;
        for (size_t idx : idxs) {
            float orig = p->w[idx], ana = saved_g[idx];
            p->w[idx] = orig + eps; float lp = eval_loss();
            p->w[idx] = orig - eps; float lm = eval_loss();
            p->w[idx] = orig;
            float num = (lp - lm) / (2.0f * eps);
            float abs_err = std::fabs(ana - num);
            float scale = std::max(std::fabs(ana), std::fabs(num));
            float rel = abs_err / std::max(1e-3f, scale);
            max_rel = std::max(max_rel, rel);
            if (abs_err > 1e-4f + 5e-3f * scale) ok = false;
        }
        if (!ok) all_ok = false;
        worst_rel = std::max(worst_rel, max_rel);
        std::cout << "  vk grad-check " << std::left << std::setw(18) << name
                  << " max_rel_err=" << std::scientific << max_rel << " -> " << (ok ? "PASS" : "FAIL") << "\n";
    }
    std::cout << "Overall Vulkan grad-check: " << (all_ok ? "PASS" : "FAIL") << " (worst_rel=" << worst_rel << std::fixed << ")\n";
    return all_ok ? 0 : 1;
}

static int run_parity_check(const std::string& bld_path, const std::string& engine_bin) {
    ThreadPool pool(1);
    std::vector<BldSample> samples;
    if (!load_bld(bld_path, samples) || samples.empty()) return 1;
    ModelConfig cfg;
    cfg.vocab_size = tok::VOCAB_SIZE; cfg.d_model = 256; cfg.d_ff = 768;
    cfg.n_heads = 4; cfg.n_kv_heads = 2; cfg.window_size = 128;
    cfg.prelude_layers = 1; cfg.core_layers = 4; cfg.coda_layers = 1;
    cfg.gqa_every = 2; cfg.mtp_heads = 3; cfg.min_loops = 1; cfg.max_loops = 6; cfg.num_threads = 1;
    TrainModel m; m.init(cfg, 42, true);
    const std::string tmp_m = "/tmp/bitloop_gen2_parity.bl15";
    const std::string tmp_e = "/tmp/bitloop_gen2_eng.bin";
    if (!m.save_bl15(tmp_m)) return 1;

    // Reload quantized embed_q8 back into TrainModel so we compare architecture & SIMD math identically
    std::ifstream mis(tmp_m, std::ios::binary);
    char mg[4]; ModelConfig fc;
    mis.read(mg, 4); mis.read(reinterpret_cast<char*>(&fc), sizeof(ModelConfig));
    std::vector<int8_t> eq8(static_cast<size_t>(cfg.vocab_size) * cfg.d_model);
    std::vector<float> esc(cfg.vocab_size);
    mis.read(reinterpret_cast<char*>(eq8.data()), static_cast<std::streamsize>(eq8.size()));
    mis.read(reinterpret_cast<char*>(esc.data()), static_cast<std::streamsize>(esc.size() * sizeof(float)));
    for (int32_t v = 0; v < cfg.vocab_size; ++v)
        for (int32_t d = 0; d < cfg.d_model; ++d)
            m.embed.w[static_cast<size_t>(v) * cfg.d_model + d] = static_cast<float>(eq8[static_cast<size_t>(v) * cfg.d_model + d]) * esc[v];

    std::string cmd = engine_bin + " --parity-dump " + tmp_m + " " + bld_path + " " + tmp_e;
    if (std::system(cmd.c_str()) != 0) return 1;

    const auto& s = samples[0];
    int32_t r_think = tok::r_tok_to_loops(s.tokens[tok::R_TGT_IDX]);
    const int32_t T = tok::SEQ_LEN - 1, V = cfg.vocab_size, D = cfg.d_model;
    std::vector<float> h = m.forward_hidden(pool, s.tokens, T, tok::PHASE_SPLIT, tok::R_PREFILL, r_think, true, tok::BIDIR_PREFIX);
    std::vector<float> t_logits(static_cast<size_t>(T) * V), e_logits(static_cast<size_t>(T) * V);
    for (int32_t t = 0; t < T; ++t) {
        const float* ht = h.data() + static_cast<size_t>(t) * D;
        std::vector<int8_t> qh(D); int32_t hs = 0;
        float hsc = quantize_absmax_i8(ht, D, D, qh.data(), hs);
        for (int32_t v = 0; v < V; ++v) {
            int32_t dot = 0;
            const int8_t* er = eq8.data() + static_cast<size_t>(v) * D;
            for (int32_t d = 0; d < D; ++d) dot += int32_t(er[d]) * int32_t(qh[d]);
            t_logits[static_cast<size_t>(t) * V + v] = static_cast<float>(dot) * (esc[v] * hsc);
        }
    }
    std::ifstream eis(tmp_e, std::ios::binary);
    eis.read(reinterpret_cast<char*>(e_logits.data()), static_cast<std::streamsize>(e_logits.size() * sizeof(float)));
    float max_diff = 0.0f;
    int worst_t = 0, worst_v = 0;
    for (int32_t t = 0; t < T; ++t) {
        for (int32_t v = 0; v < V; ++v) {
            float d = std::fabs(t_logits[static_cast<size_t>(t) * V + v] - e_logits[static_cast<size_t>(t) * V + v]);
            if (d > max_diff) { max_diff = d; worst_t = t; worst_v = v; }
        }
    }
    std::cout << "Gen-2 Parity per-pos max_abs_diff:\n";
    for (int32_t tp : {0, 1, 32, 63, 77, 78, 79, 86, 92, 94}) {
        float md = 0.0f;
        for (int32_t v = 0; v < V; ++v) md = std::max(md, std::fabs(t_logits[static_cast<size_t>(tp) * V + v] - e_logits[static_cast<size_t>(tp) * V + v]));
        std::cout << "  t=" << tp << " max_diff=" << std::scientific << md << "\n";
    }
    double dot = 0.0, nt = 0.0, ne = 0.0, sum_abs = 0.0;
    int32_t argmax_match = 0;
    for (int32_t t = 0; t < T; ++t) {
        int32_t at = 0, ae = 0;
        for (int32_t v = 0; v < V; ++v) {
            float a = t_logits[static_cast<size_t>(t) * V + v];
            float b = e_logits[static_cast<size_t>(t) * V + v];
            dot += double(a) * b; nt += double(a) * a; ne += double(b) * b;
            sum_abs += std::fabs(a - b);
            if (a > t_logits[static_cast<size_t>(t) * V + at]) at = v;
            if (b > e_logits[static_cast<size_t>(t) * V + ae]) ae = v;
        }
        if (at == ae) ++argmax_match;
    }
    double cosine = dot / (std::sqrt(nt) * std::sqrt(ne) + 1e-12);
    double mean_abs = sum_abs / static_cast<double>(static_cast<size_t>(T) * V);
    std::cout << "Gen-2 Parity Check (magic=" << std::string(mg, 4) << ", " << T << "x" << V
              << " logits): max_abs_diff=" << std::scientific << max_diff
              << " mean_abs_diff=" << mean_abs
              << " cosine=" << std::fixed << std::setprecision(8) << cosine
              << " argmax=" << argmax_match << "/" << T
              << " (worst t=" << worst_t << ", v=" << worst_v
              << ", train=" << std::setprecision(5) << t_logits[static_cast<size_t>(worst_t) * V + worst_v]
              << ", eng=" << e_logits[static_cast<size_t>(worst_t) * V + worst_v] << ") -> "
              << (cosine > 0.999 ? "PASS (INT8 rounding boundary flips)" : "FAIL") << "\n";
    return (cosine > 0.999) ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc >= 4 && std::string(argv[1]) == "--parity-check") return run_parity_check(argv[2], argv[3]);
    bool has_grad_check = false;
    std::string device_arg = "cpu";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--grad-check") has_grad_check = true;
        else if (a == "--device" && i + 1 < argc) device_arg = argv[++i];
    }
    if (has_grad_check) {
        float ls = 0.0f, tb = 1.0f;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--label-smooth" && i + 1 < argc) ls = std::max(0.0f, std::min(0.5f, std::strtof(argv[++i], nullptr)));
            else if (a == "--tactical-boost" && i + 1 < argc) tb = std::max(0.1f, std::strtof(argv[++i], nullptr));
        }
        return (device_arg == "vulkan") ? run_grad_check_vk(ls, tb) : run_grad_check(ls, tb);
    }
    if (argc < 3) {
        std::cerr << "Usage: ./bitloop_train <train.bld> <out.bl15> [--val val.bld] [--eval-every N] [--eval-samples M]\n"
                  << "                       [--best-out best.bl15] [--ckpt model.bl15t] [--resume model.bl15t]\n"
                  << "                       [--steps N] [--batch B] [--lr F] [--threads T] [--d-model D] [--seed S]\n"
                  << "       ./bitloop_train --grad-check\n";
        return 1;
    }

    std::string data_path = argv[1], out_path = argv[2];
    std::string val_path, best_out, ckpt_path, resume_path, device = "cpu";
    int32_t steps = 50, batch = 4, grad_accum = 1, warmup = 0, eval_every = 100, eval_samples = 400, ar_samples = 100;
    int32_t threads = std::min(4, std::max(1, int(std::thread::hardware_concurrency())));
    int32_t d_model = 256;
    float lr = 3e-3f;
    float min_lr_arg = -1.0f;
    float cand_drop = 0.5f;
    float ema_decay = 0.0f;
    float label_smooth = 0.0f;
    float tactical_boost = 1.0f;
    uint32_t seed = 123;

    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--val" && i + 1 < argc) val_path = argv[++i];
        else if (a == "--best-out" && i + 1 < argc) best_out = argv[++i];
        else if (a == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
        else if (a == "--resume" && i + 1 < argc) resume_path = argv[++i];
        else if (a == "--steps" && i + 1 < argc) steps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--warmup" && i + 1 < argc) warmup = std::max(0, std::atoi(argv[++i]));
        else if (a == "--batch" && i + 1 < argc) batch = std::max(1, std::atoi(argv[++i]));
        else if (a == "--grad-accum" && i + 1 < argc) grad_accum = std::max(1, std::atoi(argv[++i]));
        else if (a == "--eval-every" && i + 1 < argc) eval_every = std::max(1, std::atoi(argv[++i]));
        else if (a == "--eval-samples" && i + 1 < argc) eval_samples = std::max(1, std::atoi(argv[++i]));
        else if (a == "--ar-samples" && i + 1 < argc) ar_samples = std::max(0, std::atoi(argv[++i]));
        else if (a == "--lr" && i + 1 < argc) lr = std::strtof(argv[++i], nullptr);
        else if (a == "--min-lr" && i + 1 < argc) min_lr_arg = std::strtof(argv[++i], nullptr);
        else if (a == "--cand-drop" && i + 1 < argc) cand_drop = std::max(0.0f, std::min(1.0f, std::strtof(argv[++i], nullptr)));
        else if (a == "--ema" && i + 1 < argc) ema_decay = std::max(0.0f, std::min(0.99999f, std::strtof(argv[++i], nullptr)));
        else if (a == "--label-smooth" && i + 1 < argc) label_smooth = std::max(0.0f, std::min(0.5f, std::strtof(argv[++i], nullptr)));
        else if (a == "--tactical-boost" && i + 1 < argc) tactical_boost = std::max(0.1f, std::strtof(argv[++i], nullptr));
        else if (a == "--threads" && i + 1 < argc) threads = std::max(1, std::atoi(argv[++i]));
        else if (a == "--d-model" && i + 1 < argc) d_model = std::max(64, std::atoi(argv[++i]));
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else if (a == "--device" && i + 1 < argc) device = argv[++i];
    }
    const bool use_vulkan = (device == "vulkan");
    if (device != "cpu" && device != "vulkan") {
        std::cerr << "Invalid --device: " << device << " (expected cpu|vulkan)\n";
        return 1;
    }
    VkGemm vk_gemm;
    if (use_vulkan) {
        std::string vk_err;
        if (!vk_gemm.init(&vk_err)) {
            std::cerr << "Vulkan init failed: " << vk_err << "\n";
            return 1;
        }
    }
    if (best_out.empty()) best_out = out_path;
    const bool use_ema = (ema_decay > 0.0f);

    std::vector<BldSample> train_samples, val_samples;
    if (!load_bld(data_path, train_samples) || train_samples.empty()) {
        std::cerr << "Failed to load non-empty BLD dataset: " << data_path << "\n";
        return 1;
    }
    if (!val_path.empty() && !load_bld(val_path, val_samples)) {
        std::cerr << "Failed to load validation BLD: " << val_path << "\n";
        return 1;
    }

    TrainModel model;
    int32_t start_step = 0;
    uint64_t cursor = 0;
    float best_val_loss = 1e30f;
    bool loaded_ema = false;

    if (!resume_path.empty()) {
        if (!model.load_ckpt(resume_path, start_step, cursor, best_val_loss, loaded_ema)) {
            std::cerr << "Failed to resume checkpoint: " << resume_path << "\n";
            return 1;
        }
        model.cfg.num_threads = threads;
        if (use_ema && !loaded_ema) model.init_ema();
        std::cout << "Resumed from " << resume_path << " at step=" << start_step
                  << " cursor=" << cursor << " best_val=" << best_val_loss
                  << " ema=" << (use_ema ? (loaded_ema ? "restored" : "init_from_w") : "off") << "\n";
    } else {
        ModelConfig cfg;
        cfg.vocab_size = tok::VOCAB_SIZE;
        cfg.d_model = d_model;
        cfg.d_ff = ((d_model * 3 + 127) / 128) * 128;
        cfg.n_heads = std::max(1, d_model / 64);
        cfg.n_kv_heads = std::max(1, cfg.n_heads / 2);
        cfg.window_size = 128;
        cfg.prelude_layers = 1;
        cfg.core_layers = 4;
        cfg.coda_layers = 1;
        cfg.gqa_every = 2;
        cfg.mtp_heads = 3;
        cfg.min_loops = 1;
        cfg.max_loops = 6;
        cfg.num_threads = threads;
        model.init(cfg, 42);
        if (use_ema) model.init_ema();
    }

    ThreadPool pool(threads);
    auto params = model.all_params();
    size_t total_params = 0;
    for (auto* p : params) total_params += p->w.size();
    std::cout << "BitLoop-Chess " << (model.is_gen2 ? "Gen-2 (BL16 Prefix-LM+2D+LegalMask)" : "Gen-1 (BL15)")
              << " Trainer [device=" << device << (use_vulkan ? ("/" + vk_gemm.device_name()) : "") << "]"
              << " (96-tok <thinking>, batch=" << batch << "x" << grad_accum
              << ", warmup=" << warmup << ", cand_drop=" << cand_drop << ", ema=" << ema_decay
              << ", label_smooth=" << label_smooth << ", tac_boost=" << tactical_boost
              << ", ar_samples=" << ar_samples << ")"
              << " | train=" << train_samples.size() << " val=" << val_samples.size()
              << " | d_model=" << model.cfg.d_model << " d_ff=" << model.cfg.d_ff
              << " params=" << total_params << " threads=" << threads << "\n";

    std::vector<size_t> order(train_samples.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    if (cursor >= order.size()) cursor %= order.size();
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    double best_ar_m1 = -1.0;
    if (!resume_path.empty()) best_val_loss = 1e30f; // Loss weights changed in Phase 4

    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f, wd = 0.01f, max_norm = 1.0f;
    const float min_lr = (min_lr_arg >= 0.0f) ? min_lr_arg : (lr * 0.1f);
    const int32_t end_step = start_step + steps;

    // Data-parallel batch workers (zero inner-layer barrier overhead!)
    const int32_t eff_batch = batch * grad_accum;
    const int32_t n_dp = std::max(1, std::min(eff_batch, threads));
    std::vector<TrainModel> workers(n_dp);
    std::vector<std::vector<Param*>> w_params(n_dp);
    std::vector<std::vector<LinearParam*>> w_linears(n_dp);
    auto m_linears = model.all_linears();
    for (int32_t w = 0; w < n_dp; ++w) {
        workers[w].init(model.cfg, 42, model.is_gen2);
        w_params[w] = workers[w].all_params();
        w_linears[w] = workers[w].all_linears();
        for (auto* p : w_params[w]) { p->m.clear(); p->v.clear(); p->ema_w.clear(); }
    }
    std::vector<ThreadPool> dp_inner(n_dp); // 1-thread inner pools

    auto sync_workers = [&](bool zero_grads) {
        for (int32_t w = 0; w < n_dp; ++w) {
            for (size_t k = 0; k < params.size(); ++k) {
                std::memcpy(w_params[w][k]->w.data(), params[k]->w.data(), params[k]->w.size() * sizeof(float));
                if (zero_grads) w_params[w][k]->zero_grad();
            }
            for (size_t k = 0; k < m_linears.size(); ++k) {
                w_linears[w][k]->shared_w_eff = m_linears[k]->w_eff_cache.data();
                w_linears[w][k]->cache_valid = false;
            }
        }
    };

    VkTrainWorkspace vk_ws;
    auto t_start = std::chrono::steady_clock::now();
    for (int32_t s = start_step + 1; s <= end_step; ++s) {
        for (auto* p : params) p->zero_grad();
        model.refresh_linear_caches(true);
        if (use_vulkan) model.upload_vk_weights(vk_gemm);

        std::vector<size_t> batch_idxs(eff_batch);
        std::vector<uint8_t> batch_drop(eff_batch, 0);
        for (int32_t b = 0; b < eff_batch; ++b) {
            if (cursor >= order.size()) {
                std::shuffle(order.begin(), order.end(), rng);
                cursor = 0;
            }
            batch_idxs[b] = order[cursor++];
            batch_drop[b] = (u01(rng) < cand_drop) ? 1 : 0;
        }

        // Run batch either on Vulkan Compute GEMM (batched [B*T, D]) or CPU data-parallel workers
        float batch_loss = 0.0f;
        if (use_vulkan) {
            for (int32_t mb = 0; mb < eff_batch; mb += batch) {
                int32_t cur_b = std::min(batch, eff_batch - mb);
                std::vector<const uint16_t*> tok_ptrs(cur_b);
                std::vector<uint8_t> drops(cur_b);
                std::vector<float> sws(cur_b);
                std::vector<std::vector<uint16_t>> llegals(cur_b);
                std::vector<int32_t> rths(cur_b);
                for (int32_t i = 0; i < cur_b; ++i) {
                    const auto& smp = train_samples[batch_idxs[mb + i]];
                    tok_ptrs[i] = smp.tokens;
                    drops[i] = batch_drop[mb + i];
                    uint16_t tag = smp.tokens[80];
                    sws[i] = (tag == tok::TAG_CAPTURE || tag == tok::TAG_CHECK || tag == tok::TAG_PROMO) ? tactical_boost : 1.0f;
                    rths[i] = tok::r_tok_to_loops(smp.tokens[tok::R_TGT_IDX]);
                    llegals[i] = extract_legal_ids(smp.tokens);
                }
                float mb_loss = 0.0f;
                if (!forward_backward_batch_vk(vk_gemm, vk_ws, pool, model, tok_ptrs, drops, sws, llegals, rths,
                                               tok::SEQ_LEN, tok::IN_LEN, tok::OUT_END, tok::PV_POS,
                                               tok::MOVE_TGT_IDX, tok::PHASE_SPLIT, tok::R_PREFILL, true,
                                               label_smooth, tok::BIDIR_PREFIX, mb_loss, false)) {
                    std::cerr << "Vulkan forward_backward_batch_vk failed at step " << s << "\n";
                    return 1;
                }
                batch_loss += mb_loss;
            }
        } else {
            sync_workers(true);
            std::vector<float> w_loss(n_dp, 0.0f);
            std::atomic<int32_t> next_b{0};
            pool.run([&](int tid, int nt) {
                (void)nt;
                if (tid >= n_dp) return;
                int32_t b = 0;
                while ((b = next_b.fetch_add(1, std::memory_order_relaxed)) < eff_batch) {
                    const auto& smp = train_samples[batch_idxs[b]];
                    uint16_t tag = smp.tokens[80];
                    float s_w = (tag == tok::TAG_CAPTURE || tag == tok::TAG_CHECK || tag == tok::TAG_PROMO)
                                    ? tactical_boost : 1.0f;
                    int32_t r_think = tok::r_tok_to_loops(smp.tokens[tok::R_TGT_IDX]);
                    auto legal_ids = extract_legal_ids(smp.tokens);
                    w_loss[tid] += workers[tid].forward_backward_sample(
                        dp_inner[tid], smp.tokens, tok::SEQ_LEN, tok::IN_LEN, tok::OUT_END,
                        tok::PV_POS, tok::MOVE_TGT_IDX, tok::PHASE_SPLIT, tok::R_PREFILL, r_think, true,
                        batch_drop[b] != 0, label_smooth, s_w, &legal_ids, tok::BIDIR_PREFIX);
                }
            });
            for (int32_t w = 0; w < n_dp; ++w) {
                batch_loss += w_loss[w];
                for (size_t k = 0; k < params.size(); ++k) {
                    LinearParam::axpy_f32(params[k]->g.data(), w_params[w][k]->g.data(), 1.0f, static_cast<int32_t>(params[k]->g.size()));
                }
            }
        }
        batch_loss /= static_cast<float>(eff_batch);

        double inv_b = 1.0 / static_cast<double>(eff_batch);
        double gnorm_sq = 0.0;
        for (auto* p : params) gnorm_sq += p->grad_sq_sum() * inv_b * inv_b;
        double gnorm = std::sqrt(gnorm_sq);
        float gscale = static_cast<float>(inv_b);
        if (gnorm > max_norm) gscale *= static_cast<float>(max_norm / (gnorm + 1e-12));

        int32_t local_s = s - start_step;
        float cur_lr = lr;
        if (warmup > 0 && local_s <= warmup) {
            cur_lr = lr * (static_cast<float>(local_s) / static_cast<float>(warmup));
        } else {
            int32_t decay_steps = std::max(1, steps - warmup);
            float prog = (decay_steps > 1) ? float(local_s - warmup - 1) / float(decay_steps - 1) : 1.0f;
            cur_lr = min_lr + 0.5f * (lr - min_lr) * (1.0f + std::cos(3.14159265f * prog));
        }
        float bc1 = 1.0f - std::pow(beta1, static_cast<float>(s));
        float bc2 = 1.0f - std::pow(beta2, static_cast<float>(s));
        for (auto* p : params) {
            p->adamw_step(cur_lr, beta1, beta2, eps, wd, bc1, bc2, gscale);
            if (use_ema) p->update_ema(ema_decay);
        }

        if (s == start_step + 1 || s % 10 == 0 || s == end_step) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            std::cout << "  step " << std::setw(4) << s << "/" << end_step
                      << " | loss=" << std::fixed << std::setprecision(4) << batch_loss
                      << " | gnorm=" << std::setprecision(3) << gnorm
                      << " | lr=" << std::scientific << std::setprecision(2) << cur_lr
                      << " | t=" << std::fixed << std::setprecision(1) << sec << "s\n" << std::flush;
        }

        if (!val_samples.empty() && (s % eval_every == 0 || s == end_step)) {
            if (use_ema) model.swap_ema();
            model.refresh_linear_caches(true);
            sync_workers(false);
            EvalMetrics em = model.evaluate_dp(pool, workers, dp_inner, val_samples,
                                               static_cast<size_t>(eval_samples),
                                               static_cast<size_t>(ar_samples));
            std::cout << "  [VAL step " << s << (use_ema ? " EMA" : "") << "] val_loss=" << std::fixed << std::setprecision(4) << em.val_loss
                      << " | ar_m1_top1=" << std::setprecision(2) << em.ar_m1_top1 << "%"
                      << " | ar_m1_top3=" << em.ar_m1_top3 << "%"
                      << " | ar_threat_acc=" << em.ar_threat_acc << "%"
                      << " | ar_t_bin_acc=" << em.ar_t_bin_acc << "%"
                      << " | ar_E600_m1=" << em.ar_e600_m1 << "%(" << em.n_e600 << ")"
                      << " | ar_E2500_m1=" << em.ar_e2500_m1 << "%(" << em.n_e2500 << ")"
                      << " | m2_opp=" << em.m2_top1 << "%";
            bool is_best = (em.ar_m1_top1 > best_ar_m1 ||
                            (em.ar_m1_top1 == best_ar_m1 && em.val_loss < best_val_loss));
            if (is_best) {
                best_ar_m1 = em.ar_m1_top1;
                best_val_loss = static_cast<float>(em.val_loss);
                model.save_bl15(best_out);
                std::cout << "  *NEW BEST -> " << best_out << "*";
            }
            if (use_ema) model.swap_ema();
            if (!ckpt_path.empty() && !model.save_ckpt(ckpt_path, s, cursor, best_val_loss)) {
                std::cerr << "  [WARN] failed to save checkpoint -> " << ckpt_path;
            }
            std::cout << "\n" << std::flush;
        }
    }

    if (use_ema) model.swap_ema();
    bool saved_bl = model.save_bl15(out_path);
    if (use_ema) model.swap_ema();
    if (!saved_bl) {
        std::cerr << "Failed to export .bl15: " << out_path << "\n";
        return 1;
    }
    if (!ckpt_path.empty() && !model.save_ckpt(ckpt_path, end_step, cursor, best_val_loss)) {
        std::cerr << "Failed to save .bl15t checkpoint: " << ckpt_path << "\n";
        return 1;
    }
    std::cout << "Saved final I2 checkpoint -> " << out_path;
    if (!ckpt_path.empty()) std::cout << " (master -> " << ckpt_path << ")";
    std::cout << "\n";
    return 0;
}
