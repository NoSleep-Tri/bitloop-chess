#pragma once
// rl_engine.hpp — Pure C++17 Batched Self-Play PUCT, Online Self-Critique, Ring Replay Buffer & Arena
// Zero Python, zero external libs, zero CUDA (shared by bitloop_train_cuda.cu --rl and CPU unit tests).

#include "bl_lang.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bitloop {

constexpr int32_t MAX_RL_PI = 16;

struct RlSample {
    uint16_t tokens[tok::SEQ_LEN_V5] = {};
    uint8_t sq_feat[64] = {};
    uint8_t sq_safety[64] = {};
    uint8_t is_refute = 0;
    uint8_t n_pairs = 0;
    uint8_t n_pi = 0;
    uint8_t pad = 0;
    uint16_t pair_good[MAX_PAIRS_V4] = {};
    uint16_t pair_bad[MAX_PAIRS_V4] = {};
    uint16_t pi_ids[MAX_RL_PI] = {};
    float pi_probs[MAX_RL_PI] = {};
    float z_outcome = 0.0f; // [-1, +1] from STM perspective
    int32_t iter_id = 0;
};
static_assert(sizeof(RlSample) == 476, "RlSample layout check");

// Sliding-window replay buffer keeping the most recent window_iters buckets (plus global capacity cap).
struct RingReplayBuffer {
    std::deque<std::vector<RlSample>> buckets;
    size_t cap = 100000;
    size_t window_iters = 4;
    size_t total = 0;

    explicit RingReplayBuffer(size_t capacity = 100000, size_t win_iters = 4)
        : cap(std::max<size_t>(1, capacity)), window_iters(std::max<size_t>(1, win_iters)) {
        buckets.emplace_back();
    }

    void begin_iter(int32_t /*iter_id*/) {
        buckets.emplace_back();
        while (buckets.size() > window_iters) {
            total -= buckets.front().size();
            buckets.pop_front();
        }
    }

    void push(const RlSample& s) {
        if (buckets.empty()) buckets.emplace_back();
        if (total >= cap) {
            while (total >= cap && !buckets.empty()) {
                if (!buckets.front().empty()) {
                    buckets.front().erase(buckets.front().begin());
                    --total;
                    break;
                }
                if (buckets.size() > 1) buckets.pop_front();
                else break;
            }
        }
        buckets.back().push_back(s);
        ++total;
    }

    size_t size() const { return total; }
    size_t num_buckets() const { return buckets.size(); }

    const RlSample& sample(std::mt19937& rng) const {
        std::uniform_int_distribution<size_t> ud(0, total - 1);
        size_t idx = ud(rng);
        for (const auto& bk : buckets) {
            if (idx < bk.size()) return bk[idx];
            idx -= bk.size();
        }
        return buckets.back().back();
    }

    const RlSample& recent(size_t rev_idx) const {
        for (auto it = buckets.rbegin(); it != buckets.rend(); ++it) {
            if (rev_idx < it->size()) return (*it)[it->size() - 1 - rev_idx];
            rev_idx -= it->size();
        }
        return buckets.back().back();
    }
};

inline bool rl_is_insufficient_material(const ChessBoard& b) {
    int wp = 0, wn = 0, wb = 0, wr = 0, wq = 0;
    int bp = 0, bn = 0, bb = 0, br = 0, bq = 0;
    int wbc = -1, bbc = -1;
    for (int s = 0; s < 64; ++s) {
        uint8_t p = b.sq[s];
        switch (p) {
            case P_WP: ++wp; break;
            case P_WN: ++wn; break;
            case P_WB: ++wb; wbc = ((s >> 3) + (s & 7)) & 1; break;
            case P_WR: ++wr; break;
            case P_WQ: ++wq; break;
            case P_BP: ++bp; break;
            case P_BN: ++bn; break;
            case P_BB: ++bb; bbc = ((s >> 3) + (s & 7)) & 1; break;
            case P_BR: ++br; break;
            case P_BQ: ++bq; break;
            default: break;
        }
    }
    if (wp + bp + wr + br + wq + bq > 0) return false;
    int wm = wn + wb, bm = bn + bb;
    if (wm == 0 && bm == 0) return true;
    if ((wm == 1 && bm == 0) || (wm == 0 && bm == 1)) return true;
    if (wn == 0 && bn == 0 && wb == 1 && bb == 1 && wbc == bbc) return true;
    return false;
}

inline void rl_softmax_inplace(std::vector<float>& logits, float temp = 1.0f) {
    if (logits.empty()) return;
    float inv_t = 1.0f / std::max(1e-4f, temp);
    float mx = -1e30f;
    for (float x : logits) mx = std::max(mx, x * inv_t);
    double sum = 0.0;
    for (float& x : logits) {
        float e = std::exp(std::max(-60.0f, x * inv_t - mx));
        x = e;
        sum += e;
    }
    float inv_s = (sum > 0.0) ? static_cast<float>(1.0 / sum) : (1.0f / static_cast<float>(logits.size()));
    for (float& x : logits) x *= inv_s;
}

inline void rl_add_dirichlet_noise(std::vector<float>& probs, float alpha, float eps, std::mt19937& rng) {
    if (probs.size() <= 1 || eps <= 0.0f) return;
    std::gamma_distribution<float> gd(alpha, 1.0f);
    std::vector<float> noise(probs.size(), 0.0f);
    float sum = 0.0f;
    for (float& x : noise) { x = gd(rng); sum += x; }
    if (sum <= 0.0f) return;
    float inv_s = 1.0f / sum;
    for (size_t i = 0; i < probs.size(); ++i) {
        probs[i] = (1.0f - eps) * probs[i] + eps * (noise[i] * inv_s);
    }
}

struct RlMoveCand {
    Move mv;
    uint16_t tok_id = tok::EOS;
    float prior = 0.0f;
};

inline std::vector<RlMoveCand> rl_select_candidates(const ChessBoard& board,
                                                    const std::vector<Move>& legal,
                                                    const std::vector<uint16_t>& legal_toks,
                                                    const std::vector<float>& probs,
                                                    int top_k,
                                                    std::mt19937* tie_rng = nullptr) {
    std::vector<RlMoveCand> ranked;
    ranked.reserve(legal.size());
    for (size_t i = 0; i < legal.size(); ++i) ranked.push_back({legal[i], legal_toks[i], probs[i]});
    if (tie_rng) std::shuffle(ranked.begin(), ranked.end(), *tie_rng);
    std::stable_sort(ranked.begin(), ranked.end(), [](const RlMoveCand& a, const RlMoveCand& b) { return a.prior > b.prior; });

    std::vector<RlMoveCand> out;
    auto has_tok = [&](uint16_t id) {
        for (const auto& c : out) if (c.tok_id == id) return true;
        return false;
    };
    int k_take = std::min<int>(top_k, static_cast<int>(ranked.size()));
    for (int i = 0; i < k_take; ++i) out.push_back(ranked[i]);

    std::vector<std::pair<int, size_t>> caps, chks;
    for (size_t i = 0; i < ranked.size(); ++i) {
        if (has_tok(ranked[i].tok_id)) continue;
        const Move& m = ranked[i].mv;
        if ((m.flags & 3) || m.promo) {
            caps.push_back({board.mvv_lva_score(m), i});
        } else {
            ChessBoard nb = board;
            nb.make_move(m);
            if (nb.in_check(nb.white_to_move)) chks.push_back({0, i});
        }
    }
    std::sort(caps.begin(), caps.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < std::min<size_t>(4, caps.size()); ++i) {
        RlMoveCand c = ranked[caps[i].second];
        c.prior = std::max(c.prior, PUCT_INJ_FLOOR);
        out.push_back(c);
    }
    for (size_t i = 0; i < std::min<size_t>(2, chks.size()); ++i) {
        RlMoveCand c = ranked[chks[i].second];
        c.prior = std::max(c.prior, PUCT_INJ_FLOOR);
        out.push_back(c);
    }
    float psum = 0.0f;
    for (const auto& c : out) psum += c.prior;
    if (psum > 0.0f) for (auto& c : out) c.prior /= psum;
    return out;
}

inline uint16_t rl_find_worst_reply_tok(const ChessBoard& nb_after_my_move) {
    auto opp_legal = nb_after_my_move.generate_legal();
    if (opp_legal.empty()) return tok::EOS;
    struct OC { int prio; Move m; };
    std::vector<OC> oc;
    oc.reserve(opp_legal.size());
    for (const auto& om : opp_legal) {
        int pr = nb_after_my_move.mvv_lva_score(om);
        ChessBoard b2 = nb_after_my_move;
        b2.make_move(om);
        if (b2.in_check(b2.white_to_move)) pr += 50;
        oc.push_back({pr, om});
    }
    std::sort(oc.begin(), oc.end(), [](const OC& a, const OC& b) { return a.prio > b.prio; });
    size_t k = std::min<size_t>(6, oc.size());
    float best_opp_q = -1e9f;
    Move best_r = oc[0].m;
    for (size_t i = 0; i < k; ++i) {
        ChessBoard b2 = nb_after_my_move;
        b2.make_move(oc[i].m);
        float rq = -ChessBoard::qsearch_material(b2, 2, -1e9f, 1e9f);
        if (rq > best_opp_q) { best_opp_q = rq; best_r = oc[i].m; }
    }
    uint16_t id = tok::move_vocab().encode(best_r.to_uci());
    return (id == tok::UNK) ? tok::EOS : id;
}

inline bool rl_augment_sample(const RlSample& src, bool color_swap, bool h_flip, RlSample& dst) {
    BldSampleV4 tmp_s, tmp_d;
    std::memcpy(tmp_s.tokens, src.tokens, sizeof(src.tokens));
    std::memcpy(tmp_s.sq_feat, src.sq_feat, 64);
    std::memcpy(tmp_s.sq_safety, src.sq_safety, 64);
    tmp_s.is_refute = src.is_refute;
    tmp_s.n_pairs = src.n_pairs;
    std::memcpy(tmp_s.pair_good, src.pair_good, sizeof(src.pair_good));
    std::memcpy(tmp_s.pair_bad, src.pair_bad, sizeof(src.pair_bad));

    bool did_h = augment_bld_v4(tmp_s, color_swap, h_flip, tmp_d);
    dst = src;
    std::memcpy(dst.tokens, tmp_d.tokens, sizeof(dst.tokens));
    std::memcpy(dst.sq_feat, tmp_d.sq_feat, 64);
    std::memcpy(dst.sq_safety, tmp_d.sq_safety, 64);
    std::memcpy(dst.pair_good, tmp_d.pair_good, sizeof(dst.pair_good));
    std::memcpy(dst.pair_bad, tmp_d.pair_bad, sizeof(dst.pair_bad));

    const uint16_t* lv = color_swap ? move_flip_lut(false) : nullptr;
    const uint16_t* lh = did_h ? move_flip_lut(true) : nullptr;
    for (int i = 0; i < dst.n_pi && i < MAX_RL_PI; ++i) {
        uint16_t id = src.pi_ids[i];
        if (lv) id = lv[id];
        if (lh) id = lh[id];
        dst.pi_ids[i] = id;
    }
    return did_h;
}

inline void rl_fill_self_critique(const ChessBoard& board,
                                  const std::vector<uint64_t>& pos_history,
                                  const std::vector<Move>& legal,
                                  const std::vector<uint16_t>& legal_toks,
                                  const Move& m_raw, uint16_t raw_tok,
                                  const Move& m_puct, uint16_t puct_tok,
                                  RlSample& s) {
    ChessBoard nb_puct = board;
    nb_puct.make_move(m_puct);
    float q_puct = -ChessBoard::qsearch_material(nb_puct, 4, -1e9f, 1e9f);
    uint16_t r_ok = rl_find_worst_reply_tok(nb_puct);

    bool do_refute = false;
    uint16_t c_tag = tok::SYM_C0;
    uint16_t r_worst = r_ok;
    if (raw_tok != puct_tok) {
        ChessBoard nb_raw = board;
        nb_raw.make_move(m_raw);
        float q_raw = -ChessBoard::qsearch_material(nb_raw, 4, -1e9f, 1e9f);
        uint64_t rh = nb_raw.zobrist_hash();
        bool repeats_ahead = (board.material_diff_stm() >= 0 &&
                              std::find(pos_history.begin(), pos_history.end(), rh) != pos_history.end());
        if (q_raw <= q_puct - 2.0f) {
            do_refute = true; c_tag = tok::SYM_C1;
        } else if (q_raw <= q_puct - 1.0f) {
            do_refute = true; c_tag = tok::SYM_C2;
        } else if (repeats_ahead) {
            do_refute = true; c_tag = tok::SYM_C3;
        }
        if (do_refute) r_worst = rl_find_worst_reply_tok(nb_raw);
    }

    for (int i = tok::OUT_START_V5; i < tok::SEQ_LEN_V5; ++i) s.tokens[i] = tok::PAD;
    if (do_refute) {
        s.is_refute = 1;
        s.tokens[95]  = tok::SYM_D;
        s.tokens[96]  = raw_tok;
        s.tokens[97]  = tok::SYM_R;
        s.tokens[98]  = r_worst;
        s.tokens[99]  = c_tag;
        s.tokens[100] = tok::SYM_L;
        s.tokens[101] = tok::SYM_D;
        s.tokens[102] = puct_tok;
        s.tokens[103] = tok::SYM_R;
        s.tokens[104] = r_ok;
        s.tokens[105] = tok::SYM_C0;
        s.tokens[106] = tok::SYM_H;
        s.tokens[107] = tok::SYM_M;
        s.tokens[108] = puct_tok;
        s.tokens[109] = tok::EOS;
    } else {
        s.is_refute = 0;
        s.tokens[95]  = tok::SYM_D;
        s.tokens[96]  = puct_tok;
        s.tokens[97]  = tok::SYM_R;
        s.tokens[98]  = r_ok;
        s.tokens[99]  = tok::SYM_C0;
        s.tokens[100] = tok::SYM_H;
        s.tokens[101] = tok::SYM_M;
        s.tokens[102] = puct_tok;
        s.tokens[103] = tok::EOS;
    }

    // Conflict-free blunder pairs directly from live board (never m_bad == puct_tok).
    s.n_pairs = 0;
    struct BadCand { float q; uint16_t tok; };
    std::vector<BadCand> bads;
    if (do_refute && raw_tok != puct_tok) bads.push_back({-1e6f, raw_tok});
    int checked = 0;
    for (size_t i = 0; i < legal.size() && checked < 20 && bads.size() < MAX_PAIRS_V4; ++i) {
        if (legal_toks[i] == puct_tok || legal_toks[i] == raw_tok) continue;
        ChessBoard nb = board;
        nb.make_move(legal[i]);
        float qb = -ChessBoard::qsearch_material(nb, 2, -1e9f, 1e9f);
        ++checked;
        if (qb <= q_puct - 2.0f) bads.push_back({qb, legal_toks[i]});
    }
    std::sort(bads.begin(), bads.end(), [](const BadCand& a, const BadCand& b) { return a.q < b.q; });
    for (size_t i = 0; i < bads.size() && s.n_pairs < MAX_PAIRS_V4; ++i) {
        if (bads[i].tok == puct_tok) continue;
        s.pair_good[s.n_pairs] = puct_tok;
        s.pair_bad[s.n_pairs] = bads[i].tok;
        ++s.n_pairs;
    }
}

using RlEvalBatchFn = std::function<void(
    const std::vector<const uint16_t*>& in95_ptrs,
    const std::vector<const uint8_t*>& feat_ptrs,
    const std::vector<std::vector<uint16_t>>& legal_lists,
    std::vector<std::vector<float>>& out_logits,
    std::vector<float>& out_vals)>;

struct RlGameStats {
    int games = 0, wins_w = 0, draws = 0, wins_b = 0;
    int total_plies = 0;
    int total_samples = 0, refute_samples = 0;
    int mates = 0, adj = 0, reps = 0;
};

struct RlArenaStats {
    int games = 0, cand_w = 0, draws = 0, cand_l = 0;
    int mates = 0, adj = 0, reps = 0;
    double score_pct() const { return games > 0 ? 100.0 * (cand_w + 0.5 * draws) / games : 0.0; }
};

struct RlNode {
    ChessBoard board;
    std::array<uint16_t, tok::LAST12_LEN_V5> last12;
    uint64_t pos_hash = 0;
    Move move_from_parent;
    uint16_t tok_from_parent = tok::EOS;
    int parent = -1;
    int first_child = 0;
    int n_children = 0;
    int n_legal = 0;
    int visits = 0;
    float value_sum = 0.0f;
    int val_cnt = 0;
    float mate_score = 0.0f;
    float prior = 0.0f;
    int ply = 0;
    bool expanded = false;
    bool terminal = false;
    float terminal_val = 0.0f;
};

struct RlEnv {
    bool active = false;
    bool is_arena = false;
    bool cand_is_white = true;
    int game_id = 0;
    ChessBoard board = ChessBoard::startpos();
    std::array<uint16_t, tok::LAST12_LEN_V5> last12;
    std::vector<uint64_t> pos_history;
    std::vector<RlSample> traj;
    std::vector<Move> legal;
    std::vector<uint16_t> legal_toks;
    std::vector<RlNode> nodes;
    uint16_t in95[tok::IN_LEN_V5] = {};
    uint8_t feat64[64] = {};
    uint8_t safety64[64] = {};
    Move m_raw;
    uint16_t raw_tok = tok::EOS;
    int ply = 0;
    int pending_leaf = -1;
    bool leaf_queued = false;
    uint16_t leaf_in95[tok::IN_LEN_V5] = {};
    uint8_t leaf_feat64[64] = {};
    std::vector<Move> leaf_legal;
    std::vector<uint16_t> leaf_toks;
    std::mt19937 rng{42};

    RlEnv() { last12.fill(tok::PAD); }

    void reset(const std::vector<Move>& opening, int gid, bool arena = false, bool cw = true) {
        active = true;
        is_arena = arena;
        cand_is_white = cw;
        game_id = gid;
        board = ChessBoard::startpos();
        last12.fill(tok::PAD);
        pos_history.clear();
        pos_history.push_back(board.zobrist_hash());
        traj.clear();
        ply = 0;
        for (const auto& om : opening) {
            uint16_t mt = tok::move_vocab().encode(om.to_uci());
            board.make_move(om);
            pos_history.push_back(board.zobrist_hash());
            for (int k = 0; k < tok::LAST12_LEN_V5 - 1; ++k) last12[k] = last12[k + 1];
            last12[tok::LAST12_LEN_V5 - 1] = mt;
            ++ply;
        }
    }

    int cur_rep_cnt() const {
        uint64_t h = board.zobrist_hash();
        return std::min(2, std::max(0, static_cast<int>(std::count(pos_history.begin(), pos_history.end(), h)) - 1));
    }
};

inline void rl_backprop(std::vector<RlNode>& nodes, int cur, float leaf_val) {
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
}

inline void rl_expand(RlEnv& env, int u_idx, const std::vector<RlMoveCand>& cands, float rep_val_root) {
    auto& nodes = env.nodes;
    nodes[u_idx].first_child = static_cast<int>(nodes.size());
    nodes[u_idx].n_children = static_cast<int>(cands.size());
    nodes[u_idx].expanded = true;
    int child_ply = nodes[u_idx].ply + 1;
    for (const auto& mp : cands) {
        RlNode ch;
        ch.board = nodes[u_idx].board;
        ch.board.make_move(mp.mv);
        ch.pos_hash = ch.board.zobrist_hash();
        ch.ply = child_ply;
        bool is_rep = false;
        for (int a = u_idx; a >= 0; a = nodes[a].parent) {
            if (nodes[a].pos_hash == ch.pos_hash) { is_rep = true; break; }
        }
        if (!is_rep) {
            int cnt = static_cast<int>(std::count(env.pos_history.begin(), env.pos_history.end(), ch.pos_hash));
            if (cnt >= 2) is_rep = true;
        }
        if (is_rep) {
            ch.terminal = true;
            ch.terminal_val = (child_ply % 2 == 0) ? rep_val_root : -rep_val_root;
        }
        ch.last12 = nodes[u_idx].last12;
        for (int k = 0; k < tok::LAST12_LEN_V5 - 1; ++k) ch.last12[k] = ch.last12[k + 1];
        ch.last12[tok::LAST12_LEN_V5 - 1] = mp.tok_id;
        ch.move_from_parent = mp.mv;
        ch.tok_from_parent = mp.tok_id;
        ch.parent = u_idx;
        ch.prior = mp.prior;
        nodes.push_back(ch);
    }
}

inline int rl_select_leaf(RlEnv& env) {
    auto& nodes = env.nodes;
    constexpr float kCpuct = PUCT_CPUCT;
    std::uniform_real_distribution<float> tie(-1e-5f, 1e-5f);
    int cur = 0;
    while (nodes[cur].expanded && !nodes[cur].terminal && nodes[cur].n_children > 0) {
        int fc = nodes[cur].first_child, nc = nodes[cur].n_children;
        int best_c = -1;
        if (cur == 0) {
            float best_p = -1e30f;
            for (int c = fc; c < fc + nc; ++c) {
                if (nodes[c].visits == 0) {
                    float ps = nodes[c].prior + tie(env.rng);
                    if (best_c < 0 || ps > best_p) { best_p = ps; best_c = c; }
                }
            }
        }
        if (best_c < 0) {
            float sqrt_p = std::sqrt(static_cast<float>(std::max(1, nodes[cur].visits)));
            best_c = fc;
            float best_sc = -1e30f;
            for (int c = fc; c < fc + nc; ++c) {
                float q = (nodes[c].mate_score != 0.0f) ? nodes[c].mate_score
                          : (nodes[c].val_cnt > 0 ? nodes[c].value_sum / static_cast<float>(nodes[c].val_cnt) : 0.0f);
                float u = kCpuct * nodes[c].prior * (sqrt_p / static_cast<float>(1 + nodes[c].visits));
                float sc = q + u + tie(env.rng);
                if (sc > best_sc) { best_sc = sc; best_c = c; }
            }
        }
        cur = best_c;
    }
    return cur;
}

inline std::vector<Move> rl_random_opening(int n_plies, std::mt19937& rng) {
    ChessBoard b = ChessBoard::startpos();
    std::vector<Move> out;
    out.reserve(static_cast<size_t>(std::max(0, n_plies)));
    for (int p = 0; p < n_plies; ++p) {
        auto lg = b.generate_legal();
        if (lg.empty()) break;
        std::vector<Move> safe;
        float mat_b = static_cast<float>(b.material_diff_stm());
        for (const auto& m : lg) {
            if (m.promo != 0 && m.promo != 5) continue;
            ChessBoard nb = b;
            nb.make_move(m);
            if (-ChessBoard::qsearch_material(nb, 2, -1e9f, 1e9f) >= mat_b - 1.0f) safe.push_back(m);
        }
        const auto& pool = safe.empty() ? lg : safe;
        std::uniform_int_distribution<size_t> ud(0, pool.size() - 1);
        Move chosen = pool[ud(rng)];
        out.push_back(chosen);
        b.make_move(chosen);
    }
    return out;
}

inline const std::vector<std::vector<Move>>& rl_arena_openings() {
    static std::vector<std::vector<Move>> ops;
    if (!ops.empty()) return ops;
    for (int i = 0; i < 30; ++i) {
        ChessBoard b = ChessBoard::startpos();
        std::vector<Move> ms;
        std::istringstream iss(kEco30[i].moves);
        std::string uci;
        while (iss >> uci) {
            Move m;
            if (b.find_uci_move(uci, m)) { ms.push_back(m); b.make_move(m); }
        }
        ops.push_back(std::move(ms));
    }
    return ops;
}

// Plays either self-play (cand_eval only, replay != nullptr) or symmetric ECO-30 Arena (cand_eval vs best_eval).
inline void rl_run_batched_games(int n_games, int n_envs, int sims, int max_plies, int adjudicate_mat,
                                 bool use_noise, float eval_tau,
                                 const RlEvalBatchFn& cand_eval, const RlEvalBatchFn& best_eval,
                                 bool is_arena, std::mt19937& rng,
                                 RingReplayBuffer* replay,
                                 RlGameStats* gstats, RlArenaStats* astats,
                                 int tau_plies = 10,
                                 bool use_val_head = true,
                                 int32_t iter_id = 0) {
    const int E = std::max(1, std::min(n_envs, n_games));
    const int n_threads = std::max(1, std::min(E, std::min(16, static_cast<int>(std::thread::hardware_concurrency()))));
    ThreadPool pool(n_threads);
    (void)tok::move_vocab();
    (void)ChessBoard::startpos().zobrist_hash();
    std::vector<RlEnv> envs(E);
    for (int e = 0; e < E; ++e) envs[e].rng.seed(rng());
    int next_gid = 0;
    const auto& ops = rl_arena_openings();
    auto spawn = [&](RlEnv& env) {
        if (next_gid >= n_games) { env.active = false; return; }
        int gid = next_gid++;
        if (is_arena) {
            env.reset(ops[(gid / 2) % ops.size()], gid, true, (gid % 2) == 0);
        } else {
            std::uniform_int_distribution<int> od(2, 4);
            env.reset(rl_random_opening(od(rng), rng), gid, false, true);
        }
    };
    for (int e = 0; e < E; ++e) spawn(envs[e]);

    auto finish_env = [&](RlEnv& env, float white_z, const char* kind) {
        if (gstats) {
            ++gstats->games;
            gstats->total_plies += env.ply;
            if (white_z > 0.5f) ++gstats->wins_w;
            else if (white_z < -0.5f) ++gstats->wins_b;
            else ++gstats->draws;
            if (kind[0] == 'M') ++gstats->mates;
            else if (kind[0] == 'A') ++gstats->adj;
            else ++gstats->reps;
        }
        if (astats) {
            ++astats->games;
            float cz = env.cand_is_white ? white_z : -white_z;
            if (cz > 0.5f) ++astats->cand_w;
            else if (cz < -0.5f) ++astats->cand_l;
            else ++astats->draws;
            if (kind[0] == 'M') ++astats->mates;
            else if (kind[0] == 'A') ++astats->adj;
            else ++astats->reps;
        }
        if (replay) {
            for (auto& s : env.traj) {
                bool stm_white = (s.tokens[tok::TURN_IDX_V5] == tok::W_TURN);
                float z = stm_white ? white_z : -white_z;
                // Mild draw-while-ahead penalty on repetition draws to discourage premature 3-folds.
                if (kind[0] == 'R' && std::fabs(white_z) < 0.1f) {
                    ChessBoard tb;
                    tb.from_input_tokens_v5(s.tokens);
                    if (tb.material_diff_stm() >= 3) z = -0.15f;
                }
                s.z_outcome = z;
                s.iter_id = iter_id;
                replay->push(s);
            }
        }
        spawn(env);
    };

    auto eval_split = [&](const std::vector<int>& idxs,
                          const std::vector<const uint16_t*>& ip,
                          const std::vector<const uint8_t*>& fp,
                          const std::vector<std::vector<uint16_t>>& ll,
                          std::vector<std::vector<float>>& out_l,
                          std::vector<float>& out_v) {
        out_l.resize(idxs.size());
        out_v.resize(idxs.size(), 0.0f);
        if (idxs.empty()) return;
        if (!is_arena) {
            cand_eval(ip, fp, ll, out_l, out_v);
            return;
        }
        std::vector<size_t> ca, cb;
        std::vector<const uint16_t*> ip_a, ip_b;
        std::vector<const uint8_t*> fp_a, fp_b;
        std::vector<std::vector<uint16_t>> ll_a, ll_b;
        for (size_t i = 0; i < idxs.size(); ++i) {
            const RlEnv& env = envs[idxs[i]];
            bool is_cand_turn = (env.board.white_to_move == env.cand_is_white);
            if (is_cand_turn) { ca.push_back(i); ip_a.push_back(ip[i]); fp_a.push_back(fp[i]); ll_a.push_back(ll[i]); }
            else              { cb.push_back(i); ip_b.push_back(ip[i]); fp_b.push_back(fp[i]); ll_b.push_back(ll[i]); }
        }
        if (!ca.empty()) {
            std::vector<std::vector<float>> la; std::vector<float> va;
            cand_eval(ip_a, fp_a, ll_a, la, va);
            for (size_t k = 0; k < ca.size(); ++k) { out_l[ca[k]] = std::move(la[k]); out_v[ca[k]] = va[k]; }
        }
        if (!cb.empty()) {
            std::vector<std::vector<float>> lb; std::vector<float> vb;
            best_eval(ip_b, fp_b, ll_b, lb, vb);
            for (size_t k = 0; k < cb.size(); ++k) { out_l[cb[k]] = std::move(lb[k]); out_v[cb[k]] = vb[k]; }
        }
    };

    while (true) {
        pool.run([&](int tid, int nt) {
            for (int e = tid; e < E; e += nt) {
                if (envs[e].active) envs[e].legal = envs[e].board.generate_legal();
            }
        });
        std::vector<int> act;
        act.reserve(E);
        for (int e = 0; e < E; ++e) {
            while (envs[e].active) {
                RlEnv& env = envs[e];
                if (env.legal.empty()) {
                    float wz = env.board.in_check(env.board.white_to_move) ? (env.board.white_to_move ? -1.0f : 1.0f) : 0.0f;
                    finish_env(env, wz, "MATE");
                    if (env.active) env.legal = env.board.generate_legal();
                    continue;
                }
                if (env.board.halfmove >= 100 || rl_is_insufficient_material(env.board)) {
                    finish_env(env, 0.0f, "REP");
                    if (env.active) env.legal = env.board.generate_legal();
                    continue;
                }
                if (std::count(env.pos_history.begin(), env.pos_history.end(), env.board.zobrist_hash()) >= 3) {
                    finish_env(env, 0.0f, "REP");
                    if (env.active) env.legal = env.board.generate_legal();
                    continue;
                }
                if (env.ply >= max_plies) {
                    int md = env.board.material_diff_stm();
                    float wz = 0.0f;
                    if (md >= adjudicate_mat) wz = env.board.white_to_move ? 1.0f : -1.0f;
                    else if (md <= -adjudicate_mat) wz = env.board.white_to_move ? -1.0f : 1.0f;
                    finish_env(env, wz, "ADJ");
                    if (env.active) env.legal = env.board.generate_legal();
                    continue;
                }
                act.push_back(e);
                break;
            }
        }
        if (act.empty()) break;
        pool.run([&](int tid, int nt) {
            for (size_t k = tid; k < act.size(); k += nt) {
                RlEnv& env = envs[act[k]];
                env.legal_toks.resize(env.legal.size());
                for (size_t i = 0; i < env.legal.size(); ++i) env.legal_toks[i] = tok::move_vocab().encode(env.legal[i].to_uci());
                env.board.encode_input_v5(tok::ELO_BASE + 6, tok::CLK_OK, env.cur_rep_cnt(), env.last12, env.in95, nullptr);
                env.board.compute_sq_feat_and_safety(env.feat64, replay ? env.safety64 : nullptr);
            }
        });

        // 1. Batched root eval across all active envs
        std::vector<const uint16_t*> r_ip;
        std::vector<const uint8_t*> r_fp;
        std::vector<std::vector<uint16_t>> r_ll;
        r_ip.reserve(act.size()); r_fp.reserve(act.size()); r_ll.reserve(act.size());
        for (int e : act) {
            r_ip.push_back(envs[e].in95);
            r_fp.push_back(envs[e].feat64);
            r_ll.push_back(envs[e].legal_toks);
        }
        std::vector<std::vector<float>> r_logits;
        std::vector<float> r_vals;
        eval_split(act, r_ip, r_fp, r_ll, r_logits, r_vals);

        std::vector<std::vector<float>> root_priors(act.size());
        for (size_t k = 0; k < act.size(); ++k) {
            RlEnv& env = envs[act[k]];
            std::vector<float> probs = r_logits[k];
            rl_softmax_inplace(probs, 1.0f);
            size_t raw_i = 0;
            for (size_t i = 1; i < probs.size(); ++i) if (probs[i] > probs[raw_i]) raw_i = i;
            env.m_raw = env.legal[raw_i];
            env.raw_tok = env.legal_toks[raw_i];

            root_priors[k] = r_logits[k];
            rl_softmax_inplace(root_priors[k], PUCT_T);
            if (use_noise) rl_add_dirichlet_noise(root_priors[k], 0.3f, 0.25f, rng);
        }
        pool.run([&](int tid, int nt) {
            for (size_t k = tid; k < act.size(); k += nt) {
                RlEnv& env = envs[act[k]];
                env.nodes.clear();
                env.nodes.reserve(static_cast<size_t>(sims * 6 + 16));
                RlNode root;
                root.board = env.board;
                root.last12 = env.last12;
                root.pos_hash = env.board.zobrist_hash();
                root.n_legal = static_cast<int>(env.legal.size());
                root.expanded = true;
                root.visits = 1;
                env.nodes.push_back(root);
                float rep_root = (env.board.material_diff_stm() >= 0) ? PUCT_REP_CONTEMPT : 0.0f;
                auto root_cands = rl_select_candidates(env.board, env.legal, env.legal_toks, root_priors[k], PUCT_ROOT_K, &env.rng);
                rl_expand(env, 0, root_cands, rep_root);
            }
        });

        // Root mate-in-1/2 shortcut (matches bitloop_engine.cpp identically).
        std::vector<uint8_t> has_forced_mate(act.size(), 0);
        std::vector<Move> forced_mv(act.size());
        std::vector<uint16_t> forced_tok(act.size(), tok::EOS);
        pool.run([&](int tid, int nt) {
            for (size_t k = tid; k < act.size(); k += nt) {
                RlEnv& env = envs[act[k]];
                Move fm;
                if (find_mate_in_1(env.board, env.legal, fm) || find_mate_in_2(env.board, env.legal, fm)) {
                    has_forced_mate[k] = 1;
                    forced_mv[k] = fm;
                    forced_tok[k] = tok::move_vocab().encode(fm.to_uci());
                }
            }
        });

        // 2. Batched PUCT simulation rounds (1 GPU batch per sim step across all active envs)
        for (int s = 0; s < sims; ++s) {
            pool.run([&](int tid, int nt) {
                for (size_t k = tid; k < act.size(); k += nt) {
                    RlEnv& env = envs[act[k]];
                    env.leaf_queued = false;
                    if (has_forced_mate[k] || env.nodes[0].n_children <= 1) continue;
                    int cur = rl_select_leaf(env);
                    RlNode& nd = env.nodes[cur];
                    if (nd.terminal) { rl_backprop(env.nodes, cur, nd.terminal_val); continue; }
                    auto lg = nd.board.generate_legal();
                    nd.n_legal = static_cast<int>(lg.size());
                    if (lg.empty()) {
                        nd.terminal = true;
                        nd.terminal_val = nd.board.in_check(nd.board.white_to_move) ? -(100.0f - float(nd.ply)) : 0.0f;
                        rl_backprop(env.nodes, cur, nd.terminal_val);
                        continue;
                    }
                    if (nd.board.halfmove >= 100 || rl_is_insufficient_material(nd.board)) {
                        nd.terminal = true;
                        nd.terminal_val = 0.0f;
                        rl_backprop(env.nodes, cur, 0.0f);
                        continue;
                    }
                    env.pending_leaf = cur;
                    env.leaf_legal = std::move(lg);
                    env.leaf_toks.resize(env.leaf_legal.size());
                    for (size_t i = 0; i < env.leaf_legal.size(); ++i) env.leaf_toks[i] = tok::move_vocab().encode(env.leaf_legal[i].to_uci());
                    int rc = static_cast<int>(std::count(env.pos_history.begin(), env.pos_history.end(), nd.pos_hash));
                    for (int a = nd.parent; a >= 0; a = env.nodes[a].parent) {
                        if (env.nodes[a].pos_hash == nd.pos_hash) ++rc;
                    }
                    rc = std::min(2, std::max(0, rc - 1));
                    nd.board.encode_input_v5(tok::ELO_BASE + 6, tok::CLK_OK, rc, nd.last12, env.leaf_in95, env.leaf_feat64);
                    env.leaf_queued = true;
                }
            });
            std::vector<int> q_envs;
            std::vector<const uint16_t*> l_ip;
            std::vector<const uint8_t*> l_fp;
            std::vector<std::vector<uint16_t>> l_ll;
            q_envs.reserve(act.size()); l_ip.reserve(act.size()); l_fp.reserve(act.size()); l_ll.reserve(act.size());
            for (int e : act) {
                RlEnv& env = envs[e];
                if (!env.leaf_queued) continue;
                q_envs.push_back(e);
                l_ip.push_back(env.leaf_in95);
                l_fp.push_back(env.leaf_feat64);
                l_ll.push_back(env.leaf_toks);
            }
            if (q_envs.empty()) continue;
            std::vector<std::vector<float>> l_logits;
            std::vector<float> l_vals;
            eval_split(q_envs, l_ip, l_fp, l_ll, l_logits, l_vals);
            pool.run([&](int tid, int nt) {
                for (size_t k = tid; k < q_envs.size(); k += nt) {
                    RlEnv& env = envs[q_envs[k]];
                    int cur = env.pending_leaf;
                    env.pending_leaf = -1;
                    env.leaf_queued = false;
                    ChessBoard qb = env.nodes[cur].board;
                    float qm = ChessBoard::qsearch_material(qb, 4, -1e9f, 1e9f);
                    float v_mix = eval_leaf_v5_mode(env.nodes[cur].board, qm, l_vals[k], use_val_head, use_val_head ? 3 : 2);
                    std::vector<float> cp = l_logits[k];
                    rl_softmax_inplace(cp, PUCT_T);
                    auto cands = rl_select_candidates(env.nodes[cur].board, env.leaf_legal, env.leaf_toks, cp, PUCT_CHILD_K, &env.rng);
                    float rep_root = (env.board.material_diff_stm() >= 0) ? PUCT_REP_CONTEMPT : 0.0f;
                    rl_expand(env, cur, cands, rep_root);
                    rl_backprop(env.nodes, cur, v_mix);
                }
            });
        }

        // 3. Pick m_puct: self-play uses tau=1.0/0.1 visits; Arena matches bitloop_engine root score.
        std::vector<int> chosen_cs(act.size(), 0);
        for (size_t k = 0; k < act.size(); ++k) {
            if (has_forced_mate[k]) { chosen_cs[k] = -1; continue; }
            RlEnv& env = envs[act[k]];
            int fc = env.nodes[0].first_child, nc = env.nodes[0].n_children;
            int chosen_c = fc;
            float tau = use_noise ? (env.ply < tau_plies ? 1.0f : 0.1f) : eval_tau;
            std::vector<float> vraw(nc, 0.0f);
            float vsum = 0.0f;
            int mate_c = -1;
            for (int i = 0; i < nc; ++i) {
                const RlNode& cn = env.nodes[fc + i];
                if (cn.mate_score >= 50.0f && (mate_c < 0 || cn.mate_score > env.nodes[mate_c].mate_score)) mate_c = fc + i;
                vraw[i] = static_cast<float>(std::max(0, cn.visits));
                vsum += vraw[i];
            }
            if (mate_c >= 0) {
                chosen_c = mate_c;
            } else if (!use_noise && nc > 0) {
                // Exact bitloop_engine root pick: Q + 0.18*prior + 0.08*visit_ratio avoiding proven losses
                float inv_v = 1.0f / std::max(1.0f, vsum);
                int best_c = -1;
                float best_sc = -1e30f;
                for (int i = 0; i < nc; ++i) {
                    const RlNode& cn = env.nodes[fc + i];
                    if (cn.visits <= 0 || cn.mate_score <= -50.0f) continue;
                    float q = (cn.mate_score != 0.0f) ? cn.mate_score
                              : (cn.val_cnt > 0 ? cn.value_sum / static_cast<float>(cn.val_cnt) : 0.0f);
                    float sc = q + 0.18f * cn.prior + 0.08f * (vraw[i] * inv_v);
                    if (best_c < 0 || sc > best_sc + 1e-5f ||
                        (std::fabs(sc - best_sc) <= 1e-5f && (cn.visits > env.nodes[best_c].visits ||
                         (cn.visits == env.nodes[best_c].visits && cn.prior > env.nodes[best_c].prior)))) {
                        best_sc = sc;
                        best_c = fc + i;
                    }
                }
                if (best_c < 0) {
                    best_c = fc;
                    for (int i = 1; i < nc; ++i) if (env.nodes[fc + i].mate_score > env.nodes[best_c].mate_score) best_c = fc + i;
                }
                chosen_c = best_c;
            } else if (vsum > 0.0f) {
                std::vector<float> samp_p(nc, 0.0f);
                double psum = 0.0;
                for (int i = 0; i < nc; ++i) {
                    double w = (tau <= 0.05f) ? 0.0 : std::pow(std::max(1e-6f, vraw[i] / vsum), 1.0 / tau);
                    samp_p[i] = static_cast<float>(w);
                    psum += w;
                }
                if (tau <= 0.05f || psum <= 0.0) {
                    int bi = 0;
                    for (int i = 1; i < nc; ++i) if (vraw[i] > vraw[bi]) bi = i;
                    chosen_c = fc + bi;
                } else {
                    std::uniform_real_distribution<double> ud(0.0, psum);
                    double r = ud(rng), acc = 0.0;
                    chosen_c = fc + nc - 1;
                    for (int i = 0; i < nc; ++i) {
                        acc += samp_p[i];
                        if (r <= acc) { chosen_c = fc + i; break; }
                    }
                }
            }
            chosen_cs[k] = chosen_c;
        }
        pool.run([&](int tid, int nt) {
            for (size_t k = tid; k < act.size(); k += nt) {
                RlEnv& env = envs[act[k]];
                int fc = env.nodes[0].first_child, nc = env.nodes[0].n_children;
                int chosen_c = chosen_cs[k];
                Move m_puct = (chosen_c < 0) ? forced_mv[k] : env.nodes[chosen_c].move_from_parent;
                uint16_t puct_tok = (chosen_c < 0) ? forced_tok[k] : env.nodes[chosen_c].tok_from_parent;
                if (replay) {
                    RlSample s;
                    std::memcpy(s.tokens, env.in95, tok::IN_LEN_V5 * sizeof(uint16_t));
                    std::memcpy(s.sq_feat, env.feat64, 64);
                    std::memcpy(s.sq_safety, env.safety64, 64);
                    if (chosen_c < 0) {
                        s.n_pi = 1;
                        s.pi_ids[0] = puct_tok;
                        s.pi_probs[0] = 1.0f;
                    } else {
                        float vsum = 0.0f;
                        for (int i = 0; i < nc; ++i) vsum += static_cast<float>(std::max(0, env.nodes[fc + i].visits));
                        std::vector<std::pair<float, uint16_t>> vp;
                        vp.reserve(nc);
                        for (int i = 0; i < nc; ++i) {
                            float vr = static_cast<float>(std::max(0, env.nodes[fc + i].visits));
                            float pr = (vsum > 0.0f) ? (vr / vsum) : env.nodes[fc + i].prior;
                            if (pr > 0.0f) vp.push_back({pr, env.nodes[fc + i].tok_from_parent});
                        }
                        std::sort(vp.begin(), vp.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                        s.n_pi = static_cast<uint8_t>(std::min<size_t>(MAX_RL_PI, vp.size()));
                        float pnorm = 0.0f;
                        for (int i = 0; i < s.n_pi; ++i) pnorm += vp[i].first;
                        for (int i = 0; i < s.n_pi; ++i) {
                            s.pi_ids[i] = vp[i].second;
                            s.pi_probs[i] = (pnorm > 0.0f) ? (vp[i].first / pnorm) : (1.0f / static_cast<float>(s.n_pi));
                        }
                    }
                    rl_fill_self_critique(env.board, env.pos_history, env.legal, env.legal_toks,
                                          env.m_raw, env.raw_tok, m_puct, puct_tok, s);
                    env.traj.push_back(s);
                }
                env.board.make_move(m_puct);
                env.pos_history.push_back(env.board.zobrist_hash());
                for (int i = 0; i < tok::LAST12_LEN_V5 - 1; ++i) env.last12[i] = env.last12[i + 1];
                env.last12[tok::LAST12_LEN_V5 - 1] = puct_tok;
                ++env.ply;
            }
        });
        if (replay && gstats) {
            for (int e : act) {
                ++gstats->total_samples;
                if (envs[e].traj.back().is_refute) ++gstats->refute_samples;
            }
        }
    }
}

} // namespace bitloop
