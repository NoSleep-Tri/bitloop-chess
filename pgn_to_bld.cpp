// pgn_to_bld.cpp — Multi-PGN -> BL-Lang Gen-3 100-token BLD3 converter (100% C++17)
// Supports [SetUp "1"] / [FEN], [%clk], game-level dedup, 95/5 game-level split,
// Fisher-Yates train shuffle, <POS_EVAL>, <THREAT_TYPE>, <THREAT_SQ>, <TRADE>,
// <CAND> c1 c2, and detailed statistics.
//
// Usage:
//   ./pgn_to_bld <in1.pgn> [in2.pgn ...] --out-train <train.bld> --out-val <val.bld> [--max-games N] [--seed S]
//   ./pgn_to_bld <in.pgn> <out.bld> [--max-games N]

#include "bl_lang.hpp"
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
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
        white_elo = 1500;
        black_elo = 1500;
        base_sec = 180.0;
        inc_sec = 0.0;
        has_fen = false;
        fen.clear();
        result = "*";
    }
};

struct RawPly {
    ChessBoard board_before;
    std::array<uint16_t, 4> last4{};
    Move move;
    uint16_t move_tok = tok::UNK;
    uint16_t c1_tok = tok::UNK;
    uint16_t c2_tok = tok::UNK;
    uint16_t threat_tok = tok::THREAT_NONE;
    uint16_t tac_type_tok = tok::TAC_NONE;
    uint16_t pos_eval_tok = tok::POS_BASE + 5;
    uint16_t trade_tok = tok::TRD_QUIET;
    uint16_t elo_tok = tok::ELO_BASE + 3;
    uint16_t clk_tok = tok::CLK_OK;
    uint16_t t_tok = tok::T_FAST;
    uint16_t r_tok = tok::R2;
    uint16_t eval_tok = tok::EV_BASE + 5;
    uint16_t tag_tok = tok::TAG_QUIET;
};

struct ParsedGame {
    std::string dedup_key;
    std::vector<BldSampleV3> samples;
    size_t file_idx = 0;
};

struct FileStats {
    std::string path;
    size_t games_read = 0;
    size_t games_dup = 0;
    size_t games_kept = 0;
    size_t fen_fail = 0;
    size_t total_san = 0;
    size_t valid_san = 0;
    size_t samples = 0;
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
    else if (key == "Result") { h.result = val; }
    else if (key == "FEN" && !val.empty()) { h.has_fen = true; h.fen = val; }
    else if (key == "TimeControl" && val != "-" && !val.empty()) {
        auto plus = val.find('+');
        if (plus != std::string::npos) {
            h.base_sec = std::atof(val.substr(0, plus).c_str());
            h.inc_sec = std::atof(val.substr(plus + 1).c_str());
        } else {
            auto slash = val.find('/');
            if (slash != std::string::npos) h.base_sec = std::atof(val.substr(slash + 1).c_str());
            else h.base_sec = std::atof(val.c_str());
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
        if (colon == std::string::npos) {
            parts.push_back(std::atof(ts.substr(start).c_str()));
            break;
        }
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

static uint16_t fallback_think_bin(const ChessBoard& b, const Move& m, size_t n_legal) {
    int complexity = 0;
    if (n_legal >= 35) ++complexity;
    if (n_legal >= 45) ++complexity;
    if (m.flags & 1) ++complexity;
    if (m.promo) ++complexity;
    ChessBoard after = b;
    after.make_move(m);
    if (after.in_check(after.white_to_move)) ++complexity;
    return static_cast<uint16_t>(tok::T_BASE + std::min(4, complexity));
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static ParsedGame parse_game(const PgnHeaders& hdr, const std::string& movetext,
                             size_t file_idx, FileStats& st) {
    ParsedGame pg;
    pg.file_idx = file_idx;
    ChessBoard board;
    std::string init_fen = "startpos";
    if (hdr.has_fen) {
        init_fen = hdr.fen;
        if (!board.load_fen(hdr.fen)) {
            ++st.fen_fail;
            return pg;
        }
    } else {
        board.reset_startpos();
    }

    std::array<uint16_t, 4> last4 = {tok::PAD, tok::PAD, tok::PAD, tok::PAD};
    double last_clk[2] = {hdr.base_sec, hdr.base_sec};
    bool has_prev_clk[2] = {true, true};

    std::vector<RawPly> plies;
    plies.reserve(80);
    std::string first12;

    size_t i = 0, n = movetext.size();
    int paren_depth = 0;
    bool in_comment = false;
    std::string comment;
    bool has_pending_move = false;

    auto apply_clk_to_last = [&](double cur_clk) {
        if (!has_pending_move || plies.empty()) return;
        RawPly& rp = plies.back();
        int color = rp.board_before.white_to_move ? 0 : 1;
        double prev = has_prev_clk[color] ? last_clk[color] : std::max(hdr.base_sec, cur_clk);
        double dt = std::max(0.0, prev - cur_clk + hdr.inc_sec);
        double ratio = dt / std::max(1.0, prev);
        rp.clk_tok = tok::clk_to_tok(cur_clk, hdr.base_sec);
        rp.t_tok = tok::think_ratio_to_tok(ratio);
        rp.r_tok = tok::t_tok_to_r_tok(rp.t_tok);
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
            } else {
                comment.push_back(ch);
            }
            ++i;
            continue;
        }
        if (ch == '{') { in_comment = true; comment.clear(); ++i; continue; }
        if (ch == '(') { ++paren_depth; ++i; continue; }
        if (ch == ')') { if (paren_depth > 0) --paren_depth; ++i; continue; }
        if (paren_depth > 0 || std::isspace(static_cast<unsigned char>(ch))) { ++i; continue; }
        if (ch == ';') { while (i < n && movetext[i] != '\n') ++i; continue; }

        size_t start = i;
        while (i < n && !std::isspace(static_cast<unsigned char>(movetext[i])) &&
               movetext[i] != '{' && movetext[i] != '(' && movetext[i] != ')') {
            ++i;
        }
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
        if (!board.san_to_move(token, mv)) {
            has_pending_move = false;
            continue;
        }
        std::string uci = mv.to_uci();
        uint16_t m_tok = tok::move_vocab().encode(uci);
        if (m_tok == tok::UNK) {
            has_pending_move = false;
            continue;
        }
        ++st.valid_san;
        if (plies.size() < 12) {
            if (!first12.empty()) first12.push_back(' ');
            first12 += uci;
        }

        auto legal = board.generate_legal();
        // Best alternative candidate move by 1-ply static eval (deterministic 50/50 slot order).
        uint16_t alt_tok = m_tok;
        int best_alt_score = -100000000;
        for (const auto& lm : legal) {
            uint16_t lt = tok::move_vocab().encode(lm.to_uci());
            if (lt == m_tok || lt == tok::UNK) continue;
            if (lm.from == mv.from && lm.to == mv.to) continue; // skip underpromotions of the same move
            int sc = board.static_eval_move_1ply(lm);
            if (sc > best_alt_score) {
                best_alt_score = sc;
                alt_tok = lt;
            }
        }
        bool swap_cand = (splitmix64(uint64_t(plies.size()) * 131ULL + uint64_t(m_tok) * 31ULL + uint64_t(alt_tok)) & 1ULL) != 0;

        RawPly rp;
        rp.board_before = board;
        rp.last4 = last4;
        rp.move = mv;
        rp.move_tok = m_tok;
        rp.c1_tok = swap_cand ? alt_tok : m_tok;
        rp.c2_tok = swap_cand ? m_tok : alt_tok;
        auto threat = board.detect_tactical_threat();
        rp.threat_tok = threat.threat_sq_tok;
        rp.tac_type_tok = threat.threat_type_tok;
        rp.pos_eval_tok = tok::pos_cp_to_tok(board.positional_eval_cp());
        rp.trade_tok = board.classify_trade(mv);
        rp.elo_tok = tok::elo_to_tok(board.white_to_move ? hdr.white_elo : hdr.black_elo);
        rp.clk_tok = tok::CLK_OK;
        rp.t_tok = fallback_think_bin(board, mv, legal.size());
        rp.r_tok = tok::t_tok_to_r_tok(rp.t_tok);
        rp.eval_tok = tok::eval_to_tok(board.material_diff_stm());
        rp.tag_tok = board.classify_move_tag(mv);
        plies.push_back(rp);
        has_pending_move = true;

        board.make_move(mv);
        last4[0] = last4[1];
        last4[1] = last4[2];
        last4[2] = last4[3];
        last4[3] = m_tok;
    }

    if (plies.empty()) return pg;
    pg.dedup_key = init_fen + "|" + first12;
    pg.samples.reserve(plies.size());
    for (size_t idx = 0; idx < plies.size(); ++idx) {
        const RawPly& rp = plies[idx];
        BldSampleV3 s;
        rp.board_before.encode_input(rp.elo_tok, rp.clk_tok, rp.last4, s.tokens);
        s.tokens[tok::T_TGT_IDX_V3]     = rp.t_tok;
        s.tokens[tok::R_TGT_IDX_V3]     = rp.r_tok;
        s.tokens[tok::TAG_TGT_IDX_V3]   = rp.tag_tok;
        s.tokens[tok::POS_EVAL_IDX_V3]  = rp.pos_eval_tok;
        s.tokens[tok::TAC_TYPE_IDX_V3]  = rp.tac_type_tok;
        s.tokens[tok::THREAT_SQ_IDX_V3] = rp.threat_tok;
        s.tokens[tok::TRADE_IDX_V3]     = rp.trade_tok;
        s.tokens[tok::CAND_POS_V3]      = tok::CAND;
        s.tokens[tok::CAND1_V3]         = rp.c1_tok;
        s.tokens[tok::CAND2_V3]         = rp.c2_tok;
        s.tokens[tok::EVAL_V3]          = rp.eval_tok;
        s.tokens[tok::PV_POS_V3]        = tok::PV;
        for (int k = 0; k < 4; ++k) {
            s.tokens[tok::M1_PV_V3 + k] = (idx + k < plies.size()) ? plies[idx + k].move_tok : tok::EOS;
        }
        s.tokens[tok::THINK_CLOSE_V3] = tok::THINK_CLOSE;
        s.tokens[tok::MOVE_POS_V3]    = tok::MOVE_TOK;
        s.tokens[tok::MOVE_TGT_V3]    = rp.move_tok;
        s.tokens[tok::EOS_V3]         = tok::EOS;
        s.tokens[98]                  = tok::PAD;
        s.tokens[99]                  = tok::PAD;
        pg.samples.push_back(s);
    }
    return pg;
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

    // Backward-compatible 2-positional-arg mode: ./pgn_to_bld in.pgn out.bld
    if (out_train.empty() && in_paths.size() == 2) {
        out_train = in_paths[1];
        in_paths.pop_back();
    }
    if (in_paths.empty() || out_train.empty()) {
        std::cerr << "Usage:\n"
                  << "  ./pgn_to_bld <in1.pgn> [in2.pgn ...] --out-train <train.bld> --out-val <val.bld> [--max-games N] [--seed S]\n"
                  << "  ./pgn_to_bld <in.pgn> <out.bld> [--max-games N]\n";
        return 1;
    }

    std::vector<FileStats> stats(in_paths.size());
    std::unordered_set<std::string> seen;
    std::vector<ParsedGame> unique_games;
    int64_t total_read_games = 0;

    for (size_t fi = 0; fi < in_paths.size(); ++fi) {
        stats[fi].path = in_paths[fi];
        std::ifstream is(in_paths[fi]);
        if (!is) {
            std::cerr << "Cannot open PGN: " << in_paths[fi] << "\n";
            return 1;
        }
        PgnHeaders hdr;
        std::string movetext, line;
        bool in_movetext = false;

        auto flush_game = [&]() {
            if (movetext.empty()) return;
            ++stats[fi].games_read;
            ++total_read_games;
            ParsedGame pg = parse_game(hdr, movetext, fi, stats[fi]);
            hdr.reset();
            movetext.clear();
            in_movetext = false;
            if (pg.samples.empty()) return;
            if (!seen.insert(pg.dedup_key).second) {
                ++stats[fi].games_dup;
                return;
            }
            ++stats[fi].games_kept;
            stats[fi].samples += pg.samples.size();
            unique_games.push_back(std::move(pg));
        };

        while (std::getline(is, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) {
                if (in_movetext) {
                    flush_game();
                    if (max_games >= 0 && total_read_games >= max_games) break;
                }
                continue;
            }
            if (line.front() == '[') {
                if (in_movetext) {
                    flush_game();
                    if (max_games >= 0 && total_read_games >= max_games) break;
                }
                parse_header_line(line, hdr);
            } else {
                in_movetext = true;
                movetext += line;
                movetext.push_back(' ');
            }
        }
        if (in_movetext && (max_games < 0 || total_read_games < max_games)) flush_game();
        if (max_games >= 0 && total_read_games >= max_games) break;
    }

    // Deterministic 95% train / 5% val game-level split
    std::vector<size_t> order(unique_games.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::mt19937 rng(seed);
    std::vector<BldSampleV3> train_samples, val_samples;
    size_t train_games = 0, val_games = 0;

    if (!out_val.empty()) {
        std::shuffle(order.begin(), order.end(), rng);
        val_games = std::max<size_t>(unique_games.size() >= 20 ? 1 : 0, unique_games.size() / 20);
        for (size_t k = 0; k < order.size(); ++k) {
            auto& gs = unique_games[order[k]].samples;
            if (k < val_games) {
                val_samples.insert(val_samples.end(), gs.begin(), gs.end());
            } else {
                train_samples.insert(train_samples.end(), gs.begin(), gs.end());
                ++train_games;
            }
        }
        // Fisher-Yates shuffle on train samples so <E600> and <E2500+> mix uniformly.
        std::shuffle(train_samples.begin(), train_samples.end(), rng);
    } else {
        for (auto& pg : unique_games) {
            train_samples.insert(train_samples.end(), pg.samples.begin(), pg.samples.end());
            ++train_games;
        }
    }

    if (!save_bld_v3(out_train, train_samples)) {
        std::cerr << "Failed to write " << out_train << "\n";
        return 1;
    }
    if (!out_val.empty() && !save_bld_v3(out_val, val_samples)) {
        std::cerr << "Failed to write " << out_val << "\n";
        return 1;
    }

    std::array<size_t, 7> elo_cnt{};
    std::array<size_t, 5> t_cnt{};
    std::array<size_t, 6> tac_cnt{};
    std::array<size_t, 7> trd_cnt{};
    std::array<size_t, 11> pos_cnt{};
    auto accum_dist = [&](const std::vector<BldSampleV3>& vs) {
        for (const auto& s : vs) {
            int ei = int(s.tokens[70]) - int(tok::ELO_BASE);
            if (ei >= 0 && ei < 7) ++elo_cnt[ei];
            int ti = int(s.tokens[tok::T_TGT_IDX_V3]) - int(tok::T_BASE);
            if (ti >= 0 && ti < 5) ++t_cnt[ti];
            int ci = int(s.tokens[tok::TAC_TYPE_IDX_V3]) - int(tok::TAC_BASE);
            if (ci >= 0 && ci < 6) ++tac_cnt[ci];
            int ri = int(s.tokens[tok::TRADE_IDX_V3]) - int(tok::TRD_BASE);
            if (ri >= 0 && ri < 7) ++trd_cnt[ri];
            int pi = int(s.tokens[tok::POS_EVAL_IDX_V3]) - int(tok::POS_BASE);
            if (pi >= 0 && pi < 11) ++pos_cnt[pi];
        }
    };
    accum_dist(train_samples);
    accum_dist(val_samples);
    size_t total_smp = train_samples.size() + val_samples.size();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== Per-File PGN Conversion Stats (BLD3, SEQ_LEN=" << tok::SEQ_LEN_V3 << ") ===\n";
    for (const auto& fs : stats) {
        double rate = fs.total_san > 0 ? (100.0 * double(fs.valid_san) / double(fs.total_san)) : 0.0;
        std::cout << "  " << fs.path
                  << " | games=" << fs.games_read << " kept=" << fs.games_kept
                  << " dup=" << fs.games_dup << " fen_fail=" << fs.fen_fail
                  << " | SAN=" << fs.valid_san << "/" << fs.total_san << " (" << rate << "%)"
                  << " | samples=" << fs.samples << "\n";
    }
    std::cout << "\n=== Split Summary ===\n"
              << "  Train: " << train_games << " games, " << train_samples.size() << " samples -> " << out_train << "\n";
    if (!out_val.empty()) {
        std::cout << "  Val:   " << val_games << " games, " << val_samples.size() << " samples -> " << out_val << "\n";
    }
    std::cout << "\n=== <ELO_BIN> Distribution ===\n";
    for (int i = 0; i < 7; ++i) {
        double pct = total_smp ? (100.0 * double(elo_cnt[i]) / double(total_smp)) : 0.0;
        std::cout << "  " << std::left << std::setw(14) << tok::token_name(uint16_t(tok::ELO_BASE + i))
                  << std::right << std::setw(8) << elo_cnt[i] << " (" << std::setw(5) << pct << "%)\n";
    }
    std::cout << "\n=== <T_BIN> Distribution ===\n";
    for (int i = 0; i < 5; ++i) {
        double pct = total_smp ? (100.0 * double(t_cnt[i]) / double(total_smp)) : 0.0;
        std::cout << "  " << std::left << std::setw(14) << tok::token_name(uint16_t(tok::T_BASE + i))
                  << std::right << std::setw(8) << t_cnt[i] << " (" << std::setw(5) << pct << "%)\n";
    }
    std::cout << "\n=== <THREAT_TYPE> Distribution ===\n";
    for (int i = 0; i < 6; ++i) {
        double pct = total_smp ? (100.0 * double(tac_cnt[i]) / double(total_smp)) : 0.0;
        std::cout << "  " << std::left << std::setw(14) << tok::token_name(uint16_t(tok::TAC_BASE + i))
                  << std::right << std::setw(8) << tac_cnt[i] << " (" << std::setw(5) << pct << "%)\n";
    }
    std::cout << "\n=== <TRADE> Distribution ===\n";
    for (int i = 0; i < 7; ++i) {
        double pct = total_smp ? (100.0 * double(trd_cnt[i]) / double(total_smp)) : 0.0;
        std::cout << "  " << std::left << std::setw(14) << tok::token_name(uint16_t(tok::TRD_BASE + i))
                  << std::right << std::setw(8) << trd_cnt[i] << " (" << std::setw(5) << pct << "%)\n";
    }
    std::cout << "\n=== <POS_EVAL> Distribution ===\n";
    for (int i = 0; i < 11; ++i) {
        double pct = total_smp ? (100.0 * double(pos_cnt[i]) / double(total_smp)) : 0.0;
        std::cout << "  " << std::left << std::setw(14) << tok::token_name(uint16_t(tok::POS_BASE + i))
                  << std::right << std::setw(8) << pos_cnt[i] << " (" << std::setw(5) << pct << "%)\n";
    }
    return 0;
}
