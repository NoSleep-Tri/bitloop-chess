// pgn_to_bld.cpp — Multi-PGN -> BL-Lang Gen-5 BLD4 converter (100% C++17)
// Deterministic FNV-1a 95/5 game-level split, =r underpromo fix, last12, repetition tokens <P0..P2>,
// per-square input features (atk_cnt/def_cnt/pin/undef_atk), occupied-aware safety labels (undef_atk vs see),
// ~50/50 symbolic self-refutation (<D> bad <R> r_w <C1..3> <L> <D> m* <R> r_b <C0> <H> <M> m* <EOS>),
// and conflict-free (m_good, m_bad) pairs with m_bad != target_move.

#include "bl_lang.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace bitloop;

struct PgnHeaders {
    int white_elo = 1500;
    int black_elo = 1500;
    double base_sec = 180.0;
    double inc_sec = 0.0;
    bool has_fen = false;
    std::string fen;
    std::string result = "*";

    void reset() {
        white_elo = 1500; black_elo = 1500;
        base_sec = 180.0; inc_sec = 0.0;
        has_fen = false; fen.clear(); result = "*";
    }
};

struct RawPly {
    Move move;
    uint16_t move_tok = tok::UNK;
    uint16_t elo_tok = tok::ELO_BASE + 3;
    uint16_t clk_tok = tok::CLK_OK;
    int rep_cnt = 0;
    std::array<uint16_t, tok::LAST12_LEN_V5> last12{};
};

struct ParsedGame {
    std::string dedup_key;
    uint64_t game_hash = 0;
    std::string init_fen;
    bool has_fen = false;
    std::vector<RawPly> plies;
    std::vector<BldSampleV4> samples;
    size_t file_idx = 0;
    size_t c_counts[4] = {};
    size_t pair_conflict_chk = 0;
};

struct FileStats {
    std::string path;
    size_t games_read = 0, games_dup = 0, games_kept = 0, fen_fail = 0;
    size_t total_san = 0, valid_san = 0, samples = 0;
};

static bool parse_header_line(const std::string& line, PgnHeaders& h) {
    if (line.size() < 4 || line.front() != '[') return false;
    auto sp = line.find(' ');
    auto q1 = line.find('"');
    auto q2 = line.rfind('"');
    if (sp == std::string::npos || q1 == std::string::npos || q2 == std::string::npos || q2 <= q1) return true;
    std::string key = line.substr(1, sp - 1);
    std::string val = line.substr(q1 + 1, q2 - q1 - 1);
    if (key == "WhiteElo") { int v = std::atoi(val.c_str()); if (v > 0) h.white_elo = v; }
    else if (key == "BlackElo") { int v = std::atoi(val.c_str()); if (v > 0) h.black_elo = v; }
    else if (key == "Result") h.result = val;
    else if (key == "FEN" && !val.empty()) { h.has_fen = true; h.fen = val; }
    else if (key == "TimeControl" && val != "-" && !val.empty()) {
        auto plus = val.find('+');
        if (plus != std::string::npos) {
            h.base_sec = std::atof(val.substr(0, plus).c_str());
            h.inc_sec = std::atof(val.substr(plus + 1).c_str());
        } else {
            auto slash = val.find('/');
            h.base_sec = std::atof((slash != std::string::npos ? val.substr(slash + 1) : val).c_str());
            h.inc_sec = 0.0;
        }
        if (h.base_sec <= 0.0) h.base_sec = 180.0;
    }
    return true;
}

static bool parse_clk_comment(const std::string& comment, double& out_sec) {
    auto pos = comment.find("[%clk");
    if (pos == std::string::npos) return false;
    pos += 5;
    while (pos < comment.size() && std::isspace(static_cast<unsigned char>(comment[pos]))) ++pos;
    std::string ts;
    while (pos < comment.size() && comment[pos] != ']' && !std::isspace(static_cast<unsigned char>(comment[pos]))) {
        ts.push_back(comment[pos++]);
    }
    if (ts.empty()) return false;
    std::vector<double> parts;
    size_t start = 0;
    while (start <= ts.size()) {
        auto colon = ts.find(':', start);
        if (colon == std::string::npos) { parts.push_back(std::atof(ts.substr(start).c_str())); break; }
        parts.push_back(std::atof(ts.substr(start, colon - start).c_str()));
        start = colon + 1;
    }
    if (parts.size() == 3) out_sec = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2];
    else if (parts.size() == 2) out_sec = parts[0] * 60.0 + parts[1];
    else if (parts.size() == 1) out_sec = parts[0];
    else return false;
    return true;
}

static bool is_result_token(const std::string& s) {
    return s == "1-0" || s == "0-1" || s == "1/2-1/2" || s == "*";
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char ch : s) { h ^= ch; h *= 1099511628211ULL; }
    return h;
}

static uint16_t find_worst_reply_tok(const ChessBoard& b_after_m) {
    auto opp = b_after_m.generate_legal();
    if (opp.empty()) return tok::EOS;
    struct OppC { int pre; Move mv; };
    std::vector<OppC> oc;
    oc.reserve(opp.size());
    for (const auto& m : opp) {
        if (m.promo != 0 && m.promo != 5) continue;
        int sc = ((m.flags & 3) || m.promo) ? (1000 + b_after_m.mvv_lva_score(m)) : b_after_m.static_eval_move_1ply(m);
        oc.push_back({sc, m});
    }
    if (oc.empty()) oc.push_back({0, opp[0]});
    std::sort(oc.begin(), oc.end(), [](const OppC& a, const OppC& b) { return a.pre > b.pre; });
    size_t k = std::min<size_t>(6, oc.size());
    float best_q = -1e9f;
    Move best_m = oc[0].mv;
    for (size_t i = 0; i < k; ++i) {
        ChessBoard nb = b_after_m;
        nb.make_move(oc[i].mv);
        float q = -ChessBoard::qsearch_material(nb, 2, -1e9f, 1e9f);
        if (q > best_q) { best_q = q; best_m = oc[i].mv; }
    }
    uint16_t id = tok::move_vocab().encode(best_m.to_uci());
    return (id == tok::UNK) ? tok::EOS : id;
}

static ParsedGame parse_game_raw(const PgnHeaders& hdr, const std::string& movetext,
                                 size_t file_idx, FileStats& st) {
    ParsedGame pg;
    pg.file_idx = file_idx;
    pg.has_fen = hdr.has_fen;
    pg.init_fen = hdr.has_fen ? hdr.fen : "startpos";
    ChessBoard board;
    if (hdr.has_fen) {
        if (!board.load_fen(hdr.fen)) { ++st.fen_fail; return pg; }
    } else {
        board.reset_startpos();
    }

    std::array<uint16_t, tok::LAST12_LEN_V5> last12;
    last12.fill(tok::PAD);
    std::unordered_map<uint64_t, int> seen_hashes;
    seen_hashes[board.zobrist_hash()] = 1;
    double last_clk[2] = {hdr.base_sec, hdr.base_sec};
    bool has_prev_clk[2] = {true, true};
    std::string first12;
    bool has_pending_move = false;
    bool last_white = true;

    size_t i = 0, n = movetext.size();
    int paren_depth = 0;
    bool in_comment = false;
    std::string comment;
    auto apply_clk_to_last = [&](double cur_clk) {
        if (!has_pending_move || pg.plies.empty()) return;
        int color = last_white ? 0 : 1;
        pg.plies.back().clk_tok = tok::clk_to_tok(cur_clk, hdr.base_sec);
        last_clk[color] = cur_clk;
        has_prev_clk[color] = true;
    };

    while (i < n) {
        char ch = movetext[i];
        if (in_comment) {
            if (ch == '}') {
                in_comment = false;
                if (paren_depth == 0) {
                    double sec = 0.0;
                    if (parse_clk_comment(comment, sec)) apply_clk_to_last(sec);
                }
                comment.clear();
            } else comment.push_back(ch);
            ++i; continue;
        }
        if (ch == '{') { in_comment = true; comment.clear(); ++i; continue; }
        if (ch == '(') { ++paren_depth; ++i; continue; }
        if (ch == ')') { if (paren_depth > 0) --paren_depth; ++i; continue; }
        if (paren_depth > 0 || std::isspace(static_cast<unsigned char>(ch))) { ++i; continue; }
        if (ch == ';') { while (i < n && movetext[i] != '\n') ++i; continue; }
        size_t start = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(movetext[i])) &&
               movetext[i] != '{' && movetext[i] != '(' && movetext[i] != ')') ++i;
        std::string token = movetext.substr(start, i - start);
        if (token.empty() || token[0] == '$') continue;
        if (is_result_token(token)) break;
        if (std::isdigit(static_cast<unsigned char>(token[0]))) {
            auto dot = token.rfind('.');
            if (dot == std::string::npos || dot + 1 >= token.size()) continue;
            token = token.substr(dot + 1);
            if (token.empty() || is_result_token(token)) continue;
        }
        ++st.total_san;
        Move mv;
        if (!board.san_to_move(token, mv)) { has_pending_move = false; continue; }
        std::string uci = mv.to_uci();
        uint16_t m_tok = tok::move_vocab().encode(uci);
        if (m_tok == tok::UNK) { has_pending_move = false; continue; }
        ++st.valid_san;
        if (pg.plies.size() < 12) {
            if (!first12.empty()) first12.push_back(' ');
            first12 += uci;
        }

        RawPly rp;
        rp.move = mv;
        rp.move_tok = m_tok;
        rp.elo_tok = tok::elo_to_tok(board.white_to_move ? hdr.white_elo : hdr.black_elo);
        rp.clk_tok = tok::CLK_OK;
        uint64_t bh = board.zobrist_hash();
        rp.rep_cnt = std::min(2, std::max(0, seen_hashes[bh] - 1));
        rp.last12 = last12;
        last_white = board.white_to_move;
        pg.plies.push_back(rp);
        has_pending_move = true;

        board.make_move(mv);
        ++seen_hashes[board.zobrist_hash()];
        for (int k = 0; k < tok::LAST12_LEN_V5 - 1; ++k) last12[k] = last12[k + 1];
        last12[tok::LAST12_LEN_V5 - 1] = m_tok;
    }
    if (!pg.plies.empty()) {
        pg.dedup_key = pg.init_fen + "|" + first12;
        pg.game_hash = fnv1a_64(pg.dedup_key);
    }
    return pg;
}

static void build_game_v4(ParsedGame& pg) {
    ChessBoard board;
    if (pg.has_fen) board.load_fen(pg.init_fen);
    else board.reset_startpos();
    std::unordered_set<uint64_t> history_hashes;
    history_hashes.insert(board.zobrist_hash());

    pg.samples.reserve(pg.plies.size());
    for (size_t idx = 0; idx < pg.plies.size(); ++idx) {
        const RawPly& rp = pg.plies[idx];
        BldSampleV4 s;
        board.encode_input_v5(rp.elo_tok, rp.clk_tok, rp.rep_cnt, rp.last12, s.tokens, s.sq_feat);
        board.compute_sq_feat_and_safety(nullptr, s.sq_safety);
        for (int t = tok::OUT_START_V5; t < tok::SEQ_LEN_V5; ++t) s.tokens[t] = tok::PAD;

        auto legal = board.generate_legal();
        const float mat_before = static_cast<float>(board.material_diff_stm());
        struct Cand { uint16_t tok; Move mv; float q; int s1; bool is_pl; bool is_rep; uint16_t c_tag; };
        std::vector<Cand> cands;
        cands.reserve(legal.size());
        float q_best = -1e9f;
        int best_idx = 0;
        ChessBoard nb_played = board;
        nb_played.make_move(rp.move);

        for (const auto& lm : legal) {
            bool is_pl = (lm.from == rp.move.from && lm.to == rp.move.to && lm.promo == rp.move.promo);
            if (!is_pl && lm.promo != 0 && lm.promo != 5) continue;
            if (!is_pl && lm.from == rp.move.from && lm.to == rp.move.to) continue; // skip fake underpromotions
            uint16_t lt = tok::move_vocab().encode(lm.to_uci());
            if (lt == tok::UNK) continue;
            ChessBoard nb = board;
            nb.make_move(lm);
            float q = -ChessBoard::qsearch_material(nb, 4, -1e9f, 1e9f);
            int s1 = board.static_eval_move_1ply(lm);
            bool is_rep = (history_hashes.find(nb.zobrist_hash()) != history_hashes.end());
            int ci = static_cast<int>(cands.size());
            cands.push_back({lt, lm, q, s1, is_pl, is_rep, tok::SYM_C0});
            if (q > q_best || (std::fabs(q - q_best) < 1e-4f && s1 > cands[best_idx].s1)) {
                q_best = q; best_idx = ci;
            }
        }

        // Classify non-played candidates for self-refutation & conflict-free Pairwise pairs (m_bad != target_move).
        std::vector<const Cand*> bad_c3, bad_c1, bad_c2, pair_lose, pair_gap;
        for (auto& c : cands) {
            if (c.is_pl || c.tok == rp.move_tok) continue;
            float gap = q_best - c.q;
            float delta = c.q - mat_before;
            if (c.is_rep && mat_before >= 1.0f) {
                c.c_tag = tok::SYM_C3;
                bad_c3.push_back(&c);
            } else if (delta <= -2.0f || gap >= 2.0f) {
                c.c_tag = tok::SYM_C1;
                bad_c1.push_back(&c);
            } else if (gap >= 0.5f || delta <= -1.0f) {
                c.c_tag = tok::SYM_C2;
                bad_c2.push_back(&c);
            } else {
                // Lightweight tactical trap check (allows enemy check or leaves hanging friendly piece)
                ChessBoard nb = board;
                nb.make_move(c.mv);
                auto th = nb.detect_tactical_threat();
                if (th.threat_type_tok == tok::TAC_FORK || th.threat_type_tok == tok::TAC_SKEWER) {
                    c.c_tag = tok::SYM_C2;
                    bad_c2.push_back(&c);
                }
            }
            if (gap >= 2.0f) {
                if (delta <= -2.0f) pair_lose.push_back(&c);
                else pair_gap.push_back(&c);
            }
        }
        auto cmp_bad = [](const Cand* a, const Cand* b) {
            if (std::fabs(a->q - b->q) > 1e-4f) return a->q < b->q;
            if (a->s1 != b->s1) return a->s1 < b->s1;
            return a->tok < b->tok;
        };
        std::sort(bad_c1.begin(), bad_c1.end(), cmp_bad);
        std::sort(pair_lose.begin(), pair_lose.end(), cmp_bad);
        std::sort(pair_gap.begin(), pair_gap.end(), cmp_bad);

        // Pairwise: strictly m_bad != rp.move_tok so CE and Pairwise never oppose on target_move.
        uint16_t good_tok = rp.move_tok;
        s.n_pairs = 0;
        auto push_pair = [&](uint16_t bad_tok) {
            if (s.n_pairs >= MAX_PAIRS_V4 || bad_tok == good_tok || bad_tok == rp.move_tok || bad_tok == tok::UNK) return;
            for (int k = 0; k < s.n_pairs; ++k) if (s.pair_bad[k] == bad_tok) return;
            s.pair_good[s.n_pairs] = good_tok;
            s.pair_bad[s.n_pairs] = bad_tok;
            ++s.n_pairs;
        };
        for (const auto* c : pair_lose) { push_pair(c->tok); if (s.n_pairs >= MAX_PAIRS_V4) break; }
        for (const auto* c : pair_gap) { if (s.n_pairs >= MAX_PAIRS_V4) break; push_pair(c->tok); }
        for (int k = 0; k < s.n_pairs; ++k) if (s.pair_bad[k] == rp.move_tok) ++pg.pair_conflict_chk;

        // ~50/50 self-refutation vs direct output sequence
        const Cand* refute_pick = nullptr;
        if (!bad_c3.empty() && ((splitmix64(pg.game_hash + idx * 31ULL) & 3ULL) == 0ULL)) refute_pick = bad_c3[0];
        else if (!bad_c1.empty()) refute_pick = bad_c1[0];
        else if (!bad_c2.empty()) refute_pick = bad_c2[0];
        else if (!bad_c3.empty()) refute_pick = bad_c3[0];

        bool do_refute = (refute_pick != nullptr) && ((splitmix64(pg.game_hash + idx * 131ULL + rp.move_tok) & 1ULL) != 0ULL);
        uint16_t r_best = find_worst_reply_tok(nb_played);
        if (do_refute) {
            ChessBoard nb_bad = board;
            nb_bad.make_move(refute_pick->mv);
            uint16_t r_worst = find_worst_reply_tok(nb_bad);
            s.is_refute = 1;
            s.tokens[95]  = tok::SYM_D;
            s.tokens[96]  = refute_pick->tok;
            s.tokens[97]  = tok::SYM_R;
            s.tokens[98]  = r_worst;
            s.tokens[99]  = refute_pick->c_tag;
            s.tokens[100] = tok::SYM_L;
            s.tokens[101] = tok::SYM_D;
            s.tokens[102] = rp.move_tok;
            s.tokens[103] = tok::SYM_R;
            s.tokens[104] = r_best;
            s.tokens[105] = tok::SYM_C0;
            s.tokens[106] = tok::SYM_H;
            s.tokens[107] = tok::SYM_M;
            s.tokens[108] = rp.move_tok;
            s.tokens[109] = tok::EOS;
            int ci = std::max(0, std::min(3, int(refute_pick->c_tag) - int(tok::SYM_C0)));
            ++pg.c_counts[ci];
        } else {
            s.is_refute = 0;
            s.tokens[95]  = tok::SYM_D;
            s.tokens[96]  = rp.move_tok;
            s.tokens[97]  = tok::SYM_R;
            s.tokens[98]  = r_best;
            s.tokens[99]  = tok::SYM_C0;
            s.tokens[100] = tok::SYM_H;
            s.tokens[101] = tok::SYM_M;
            s.tokens[102] = rp.move_tok;
            s.tokens[103] = tok::EOS;
            ++pg.c_counts[0];
        }
        pg.samples.push_back(s);
        board.make_move(rp.move);
        history_hashes.insert(board.zobrist_hash());
    }
    pg.plies.clear();
}

int main(int argc, char** argv) {
    std::vector<std::string> in_paths;
    std::string out_train, out_val;
    int64_t max_games = -1;
    uint32_t seed = 42;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out-train" && i + 1 < argc) out_train = argv[++i];
        else if (a == "--out-val" && i + 1 < argc) out_val = argv[++i];
        else if (a == "--max-games" && i + 1 < argc) max_games = std::atoll(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        else in_paths.push_back(a);
    }
    if (out_train.empty() && in_paths.size() == 2) { out_train = in_paths[1]; in_paths.pop_back(); }
    if (in_paths.empty() || out_train.empty()) {
        std::cerr << "Usage: ./pgn_to_bld <in1.pgn> [in2.pgn ...] --out-train <train.bld> [--out-val <val.bld>] [--max-games N] [--seed S]\n";
        return 1;
    }

    std::vector<FileStats> stats(in_paths.size());
    std::unordered_set<std::string> seen;
    std::vector<ParsedGame> unique_games;
    int64_t total_read_games = 0;

    for (size_t fi = 0; fi < in_paths.size(); ++fi) {
        stats[fi].path = in_paths[fi];
        std::ifstream is(in_paths[fi]);
        if (!is) { std::cerr << "Cannot open PGN: " << in_paths[fi] << "\n"; return 1; }
        PgnHeaders hdr;
        std::string movetext, line;
        bool in_movetext = false;
        auto flush_game = [&]() {
            if (movetext.empty()) return;
            ++stats[fi].games_read;
            ++total_read_games;
            ParsedGame pg = parse_game_raw(hdr, movetext, fi, stats[fi]);
            hdr.reset(); movetext.clear(); in_movetext = false;
            if (pg.plies.empty()) return;
            if (!seen.insert(pg.dedup_key).second) { ++stats[fi].games_dup; return; }
            ++stats[fi].games_kept;
            stats[fi].samples += pg.plies.size();
            unique_games.push_back(std::move(pg));
        };
        while (std::getline(is, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) { if (in_movetext) { flush_game(); if (max_games >= 0 && total_read_games >= max_games) break; } continue; }
            if (line.front() == '[') { if (in_movetext) { flush_game(); if (max_games >= 0 && total_read_games >= max_games) break; } parse_header_line(line, hdr); }
            else { in_movetext = true; movetext += line; movetext.push_back(' '); }
        }
        if (in_movetext && (max_games < 0 || total_read_games < max_games)) flush_game();
        if (max_games >= 0 && total_read_games >= max_games) break;
    }

    (void)tok::move_vocab();
    const int n_threads = std::max(1, std::min(8, static_cast<int>(std::thread::hardware_concurrency())));
    std::cout << "Building Gen-5 BLD4 (IN=95, SEQ=112, self-refute 50/50, conflict-free pairs) for "
              << unique_games.size() << " unique games (" << n_threads << " threads)...\n" << std::flush;
    std::atomic<size_t> next_game{0};
    ThreadPool pool(n_threads);
    pool.run([&](int, int) {
        while (true) {
            size_t gi = next_game.fetch_add(1, std::memory_order_relaxed);
            if (gi >= unique_games.size()) break;
            build_game_v4(unique_games[gi]);
        }
    });

    std::mt19937 rng(seed);
    std::vector<BldSampleV4> train_samples, val_samples;
    size_t train_games = 0, val_games = 0, conflict_tot = 0;
    size_t c_tot[4] = {};
    for (auto& pg : unique_games) {
        conflict_tot += pg.pair_conflict_chk;
        for (int k = 0; k < 4; ++k) c_tot[k] += pg.c_counts[k];
        if (!out_val.empty() && (pg.game_hash % 100ULL) < 5ULL) {
            val_samples.insert(val_samples.end(), pg.samples.begin(), pg.samples.end());
            ++val_games;
        } else {
            train_samples.insert(train_samples.end(), pg.samples.begin(), pg.samples.end());
            ++train_games;
        }
    }
    if (!out_val.empty()) std::shuffle(train_samples.begin(), train_samples.end(), rng);
    if (!save_bld_v4(out_train, train_samples)) { std::cerr << "Failed to write " << out_train << "\n"; return 1; }
    if (!out_val.empty() && !save_bld_v4(out_val, val_samples)) { std::cerr << "Failed to write " << out_val << "\n"; return 1; }

    size_t occ_sq = 0, atk_cnt = 0, def_cnt = 0, undef_cnt = 0, pin_cnt = 0, see_cnt[3] = {};
    size_t ref_cnt = 0, has_pair = 0, total_pairs = 0, np_cnt[5] = {};
    size_t elo_cnt[7] = {};
    auto accum = [&](const std::vector<BldSampleV4>& vs) {
        for (const auto& s : vs) {
            int ei = int(s.tokens[tok::ELO_IDX_V5]) - int(tok::ELO_BASE);
            if (ei >= 0 && ei < 7) ++elo_cnt[ei];
            if (s.is_refute) ++ref_cnt;
            if (s.n_pairs > 0) ++has_pair;
            if (s.n_pairs <= MAX_PAIRS_V4) ++np_cnt[s.n_pairs];
            total_pairs += s.n_pairs;
            for (int q = 0; q < 64; ++q) {
                uint8_t f = s.sq_safety[q];
                if (f & SQF_ATK_OPP) ++atk_cnt;
                if (f & SQF_DEF_ME)  ++def_cnt;
                if (f & SQF_OCCUPIED) {
                    ++occ_sq;
                    if (f & SQF_UNDEF_ATK) ++undef_cnt;
                    if (f & SQF_PIN) ++pin_cnt;
                    uint8_t sb = (f >> SQF_SEE_SHIFT) & SQF_SEE_MASK;
                    if (sb < 3) ++see_cnt[sb];
                }
            }
        }
    };
    accum(train_samples);
    accum(val_samples);
    size_t total_smp = train_samples.size() + val_samples.size();
    double all_sq = double(total_smp) * 64.0;
    double occ_d = std::max(1.0, double(occ_sq));

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== Per-File PGN Stats (Gen-5 BLD4, IN=95, SEQ=112, sizeof=" << sizeof(BldSampleV4) << "B) ===\n";
    for (const auto& fs : stats) {
        double rate = fs.total_san ? (100.0 * double(fs.valid_san) / double(fs.total_san)) : 0.0;
        std::cout << "  " << fs.path << " | games=" << fs.games_read << " kept=" << fs.games_kept
                  << " dup=" << fs.games_dup << " fen_fail=" << fs.fen_fail
                  << " | SAN=" << fs.valid_san << "/" << fs.total_san << " (" << rate << "%) | samples=" << fs.samples << "\n";
    }
    std::cout << "\n=== Split Summary (fnv1a_64(dedup_key) % 100 < 5) ===\n"
              << "  Train: " << train_games << " games, " << train_samples.size() << " samples -> " << out_train << "\n";
    if (!out_val.empty()) std::cout << "  Val:   " << val_games << " games, " << val_samples.size() << " samples -> " << out_val << "\n";
    std::cout << "\n=== Occupied-Masked Safety Labels (all=" << (total_smp * 64) << ", occ=" << occ_sq
              << " [" << (100.0 * occ_d / std::max(1.0, all_sq)) << "%]) ===\n"
              << "  attacked_by_opp (all64): " << std::setw(10) << atk_cnt << " (" << (100.0 * atk_cnt / all_sq) << "%)\n"
              << "  defended_by_me  (all64): " << std::setw(10) << def_cnt << " (" << (100.0 * def_cnt / all_sq) << "%)\n"
              << "  undef_attacked  (occ)  : " << std::setw(10) << undef_cnt << " (" << (100.0 * undef_cnt / occ_d) << "% of occ)\n"
              << "  pinned_to_king  (occ)  : " << std::setw(10) << pin_cnt << " (" << (100.0 * pin_cnt / occ_d) << "% of occ)\n"
              << "  see_losing(0)   (occ)  : " << std::setw(10) << see_cnt[0] << " (" << (100.0 * see_cnt[0] / occ_d) << "% of occ)\n"
              << "  see_even(1)     (occ)  : " << std::setw(10) << see_cnt[1] << " (" << (100.0 * see_cnt[1] / occ_d) << "% of occ)\n"
              << "  see_winning(2)  (occ)  : " << std::setw(10) << see_cnt[2] << " (" << (100.0 * see_cnt[2] / occ_d) << "% of occ)\n";
    std::cout << "\n=== Symbolic Self-Refutation & Conflict-Free Pairs ===\n"
              << "  is_refute=1: " << ref_cnt << "/" << total_smp << " (" << (100.0 * ref_cnt / std::max<size_t>(1, total_smp)) << "%)"
              << " | C0=" << c_tot[0] << " C1=" << c_tot[1] << " C2=" << c_tot[2] << " C3=" << c_tot[3] << "\n"
              << "  pairs>=1: " << has_pair << "/" << total_smp << " (" << (100.0 * has_pair / std::max<size_t>(1, total_smp)) << "%)"
              << " | total_pairs=" << total_pairs << " | bad==target_conflicts=" << conflict_tot << "\n";
    for (int k = 0; k <= MAX_PAIRS_V4; ++k) {
        std::cout << "  n_pairs=" << k << ": " << std::setw(8) << np_cnt[k]
                  << " (" << (100.0 * np_cnt[k] / std::max<size_t>(1, total_smp)) << "%)\n";
    }
    return 0;
}
