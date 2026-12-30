// play_gui.cpp — Native GTK3 + Cairo/Pango interactive chess GUI for BitLoop-Chess
// Spawns ./bitloop_engine --uci over POSIX pipes and displays real-time <thinking>.
//
// Compile:
//   g++ -O3 -std=c++17 -Wall -Wextra -march=native play_gui.cpp -o play_gui $(pkg-config --cflags --libs gtk+-3.0) -pthread
// Run:
//   ./play_gui [best_chess_v5.bl15]
//   ./play_gui --check [best_chess_v5.bl15]

#include "bl_lang.hpp"
#include <gtk/gtk.h>
#include <sys/wait.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace bitloop;

struct EngineReply {
    bool ok = false;
    bool is_gen5 = false;
    uint64_t gen = 0;
    std::string bestmove;
    std::string ponder;
    std::string thinking_raw;
    std::string t_bin, r_tok, tag, threat, c1, c2, eval_tok;
    std::vector<std::string> pv;
    int depth = 0;
    int nodes = 0;
    int score_cp = 0;
    bool has_score = false;
    int time_ms = 0;
};

struct UciPipe {
    pid_t pid = -1;
    int fd_w = -1;
    int fd_r = -1;
    std::string rbuf;
    std::mutex mu;

    ~UciPipe() { stop(); }

    bool start(const std::string& engine_bin, const std::string& model_path, int elo, bool search) {
        stop();
        int in_pipe[2], out_pipe[2];
        if (pipe(in_pipe) != 0) return false;
        if (pipe(out_pipe) != 0) { close(in_pipe[0]); close(in_pipe[1]); return false; }
        pid_t p = fork();
        if (p < 0) {
            close(in_pipe[0]); close(in_pipe[1]);
            close(out_pipe[0]); close(out_pipe[1]);
            return false;
        }
        if (p == 0) {
            dup2(in_pipe[0], STDIN_FILENO);
            dup2(out_pipe[1], STDOUT_FILENO);
            close(in_pipe[0]); close(in_pipe[1]);
            close(out_pipe[0]); close(out_pipe[1]);
            std::string elo_s = std::to_string(elo);
            const char* mode_s = search ? "--search" : "--no-search";
            char* args[] = {
                const_cast<char*>(engine_bin.c_str()),
                const_cast<char*>("--uci"),
                const_cast<char*>(model_path.c_str()),
                const_cast<char*>("--elo"),
                const_cast<char*>(elo_s.c_str()),
                const_cast<char*>(mode_s),
                nullptr
            };
            execv(engine_bin.c_str(), args);
            _exit(127);
        }
        close(in_pipe[0]);
        close(out_pipe[1]);
        pid = p;
        fd_w = in_pipe[1];
        fd_r = out_pipe[0];
        rbuf.clear();

        if (!send_line("uci") || !wait_token("uciok")) { stop(); return false; }
        send_line("setoption name Hash value 128");
        send_line("setoption name Ponder value true");
        if (!send_line("isready") || !wait_token("readyok")) { stop(); return false; }
        return true;
    }

    void send_stop() {
        std::lock_guard<std::mutex> lk(mu);
        if (fd_w >= 0) send_line("stop");
    }

    void start_ponder(const std::vector<std::string>& moves) {
        std::lock_guard<std::mutex> lk(mu);
        if (fd_w < 0) return;
        std::string pos = "position startpos";
        if (!moves.empty()) {
            pos += " moves";
            for (const auto& m : moves) { pos.push_back(' '); pos += m; }
        }
        send_line("stop");
        send_line(pos);
        send_line("go ponder");
    }

    void stop() {
        std::lock_guard<std::mutex> lk(mu);
        if (fd_w >= 0) {
            const char* q = "quit\n";
            ssize_t ignored = write(fd_w, q, 5);
            (void)ignored;
            close(fd_w);
            fd_w = -1;
        }
        if (fd_r >= 0) { close(fd_r); fd_r = -1; }
        if (pid > 0) {
            int st = 0;
            waitpid(pid, &st, 0);
            pid = -1;
        }
        rbuf.clear();
    }

    bool send_line(const std::string& line) {
        if (fd_w < 0) return false;
        std::string s = line + "\n";
        size_t off = 0;
        while (off < s.size()) {
            ssize_t n = write(fd_w, s.data() + off, s.size() - off);
            if (n <= 0) return false;
            off += static_cast<size_t>(n);
        }
        return true;
    }

    bool read_line(std::string& out) {
        out.clear();
        while (true) {
            size_t nl = rbuf.find('\n');
            if (nl != std::string::npos) {
                out = rbuf.substr(0, nl);
                rbuf.erase(0, nl + 1);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                return true;
            }
            if (fd_r < 0) return false;
            char tmp[1024];
            ssize_t n = read(fd_r, tmp, sizeof(tmp));
            if (n <= 0) return false;
            rbuf.append(tmp, static_cast<size_t>(n));
        }
    }

    bool wait_token(const std::string& tok_s) {
        std::string line;
        while (read_line(line)) {
            if (line == tok_s) return true;
        }
        return false;
    }

    static void parse_thinking(const std::string& raw, EngineReply& rep) {
        rep.thinking_raw = raw;
        std::istringstream iss(raw);
        std::string tok_s;
        std::vector<std::string> toks;
        while (iss >> tok_s) toks.push_back(tok_s);
        if (toks.size() >= 3 && toks[0] == "<thinking>" && toks[1] == "<D>") {
            rep.is_gen5 = true;
            rep.c1 = toks[2];
        } else if (toks.size() >= 10 && toks[0] == "<thinking>") {
            // <thinking> <T_BIN> <Rx> <TAG> <THREAT> <CAND> c1 c2 <EVAL> <PV> m1..m4 </thinking>
            rep.is_gen5 = false;
            rep.t_bin = toks[1];
            rep.r_tok = toks[2];
            rep.tag = toks[3];
            rep.threat = toks[4];
            if (toks[5] == "<CAND>") { rep.c1 = toks[6]; rep.c2 = toks[7]; rep.eval_tok = toks[8]; }
        }
    }

    EngineReply query_go(const std::vector<std::string>& moves, uint64_t gen,
                         const std::function<void(const EngineReply&)>& live_cb = nullptr) {
        std::lock_guard<std::mutex> lk(mu);
        EngineReply rep;
        rep.gen = gen;
        std::string pos = "position startpos";
        if (!moves.empty()) {
            pos += " moves";
            for (const auto& m : moves) { pos.push_back(' '); pos += m; }
        }
        if (!send_line("stop") || !send_line(pos) || !send_line("go wtime 180000 btime 180000")) return rep;

        std::string line;
        while (read_line(line)) {
            if (line.rfind("info string ", 0) == 0) {
                parse_thinking(line.substr(12), rep);
                if (live_cb) live_cb(rep);
            } else if (line.rfind("info depth ", 0) == 0) {
                std::istringstream iss(line);
                std::string k;
                while (iss >> k) {
                    if (k == "depth") iss >> rep.depth;
                    else if (k == "nodes") iss >> rep.nodes;
                    else if (k == "time") iss >> rep.time_ms;
                    else if (k == "cp") { iss >> rep.score_cp; rep.has_score = true; }
                    else if (k == "pv") {
                        rep.pv.clear();
                        std::string pm;
                        while (iss >> pm) rep.pv.push_back(pm);
                        break;
                    }
                }
                if (live_cb) live_cb(rep);
            } else if (line.rfind("bestmove ", 0) == 0) {
                std::istringstream iss(line);
                std::string bm;
                iss >> bm >> rep.bestmove;
                std::string pk;
                if (iss >> pk && pk == "ponder") iss >> rep.ponder;
                rep.ok = !rep.bestmove.empty() && rep.bestmove != "0000";
                return rep;
            }
        }
        return rep;
    }
};

static const char* piece_glyph(uint8_t p) {
    static constexpr const char* kGlyph[13] = {
        "",
        "\u2659", "\u2658", "\u2657", "\u2656", "\u2655", "\u2654",
        "\u265F", "\u265E", "\u265D", "\u265C", "\u265B", "\u265A"
    };
    return (p <= 12) ? kGlyph[p] : "";
}

static bool parse_uci_sq(const std::string& uci, int& from_sq, int& to_sq) {
    if (uci.size() < 4) return false;
    int fc = uci[0] - 'a', fr = uci[1] - '1', tc = uci[2] - 'a', tr = uci[3] - '1';
    if (fc < 0 || fc > 7 || fr < 0 || fr > 7 || tc < 0 || tc > 7 || tr < 0 || tr > 7) return false;
    from_sq = fr * 8 + fc;
    to_sq = tr * 8 + tc;
    return true;
}

static std::string resolve_engine_bin(const char* argv0) {
    std::string p(argv0 ? argv0 : "");
    size_t sl = p.find_last_of('/');
    if (sl != std::string::npos) {
        std::string cand = p.substr(0, sl + 1) + "bitloop_engine";
        if (access(cand.c_str(), X_OK) == 0) return cand;
    }
    return "./bitloop_engine";
}

struct PlayState {
    std::string engine_bin;
    std::string model_path;
    bool human_is_white = true;
    int elo = 2500;
    bool use_search = true;
    bool thinking = false;
    bool game_over = false;
    std::atomic<uint64_t> gen{1};
    std::atomic<bool> closing{false};

    ChessBoard board = ChessBoard::startpos();
    std::vector<ChessBoard> board_hist;
    std::vector<std::string> move_hist;
    std::vector<Move> legal_moves;
    int selected_sq = -1;
    std::string last_engine_move;
    std::string last_cand_move;
    EngineReply last_reply;
    std::string status_text = "Your turn (White)";

    UciPipe pipe;
    std::mutex worker_mu;
    std::thread worker;

    GtkWidget* window = nullptr;
    GtkWidget* board_area = nullptr;
    GtkWidget* lbl_status = nullptr;
    GtkWidget* lbl_think = nullptr;
    GtkWidget* lbl_moves = nullptr;
    GtkWidget* combo_color = nullptr;
    GtkWidget* combo_elo = nullptr;
    GtkWidget* chk_search = nullptr;
    double ox = 0, oy = 0, sq_sz = 64, board_sz = 512;

    ~PlayState() {
        closing = true;
        pipe.stop();
        if (worker.joinable()) worker.join();
    }
};

struct IdlePayload {
    PlayState* st;
    EngineReply rep;
};

static void format_reply_panel(const EngineReply& rep, std::ostringstream& th) {
    if (rep.is_gen5) {
        th << rep.thinking_raw << "\n";
    } else {
        th << "<thinking>\n"
           << "  TIME/LOOP : " << rep.t_bin << "  " << rep.r_tok << "\n"
           << "  TAG       : " << rep.tag << "\n"
           << "  THREAT    : " << rep.threat << "\n"
           << "  CAND      : c1=" << rep.c1 << "  c2=" << rep.c2 << "\n"
           << "  EVAL      : " << rep.eval_tok << "\n"
           << "  PV        :";
        for (const auto& m : rep.pv) th << " " << m;
        th << "\n</thinking>\n";
    }
    if (rep.ok) {
        th << "BESTMOVE  : " << rep.bestmove;
    } else {
        th << "SEARCHING :";
        if (!rep.pv.empty()) th << " pv=" << rep.pv[0];
    }
    th << "   (depth=" << rep.depth << ", nodes=" << rep.nodes;
    if (rep.has_score) th << ", cp=" << rep.score_cp;
    th << ", " << rep.time_ms << " ms)";
}

static void refresh_play_ui(PlayState* st) {
    if (!st->window) return;
    gtk_label_set_text(GTK_LABEL(st->lbl_status), st->status_text.c_str());

    std::ostringstream th;
    if (st->last_reply.ok) {
        format_reply_panel(st->last_reply, th);
    } else if (st->thinking) {
        if (!st->last_reply.thinking_raw.empty() || st->last_reply.nodes > 0) format_reply_panel(st->last_reply, th);
        else th << "Engine thinking...";
    } else {
        th << "(No engine move yet)";
    }
    gtk_label_set_text(GTK_LABEL(st->lbl_think), th.str().c_str());

    std::ostringstream mv;
    for (size_t i = 0; i < st->move_hist.size(); ++i) {
        if (i % 2 == 0) mv << (i / 2 + 1) << ". ";
        mv << st->move_hist[i] << ((i % 2 == 0) ? " " : "   ");
        if (i % 6 == 5) mv << "\n";
    }
    gtk_label_set_text(GTK_LABEL(st->lbl_moves), mv.str().c_str());
    gtk_widget_queue_draw(st->board_area);
}

static void update_status_after_move(PlayState* st) {
    st->legal_moves = st->board.generate_legal();
    if (st->legal_moves.empty()) {
        st->game_over = true;
        if (st->board.in_check(st->board.white_to_move)) {
            st->status_text = st->board.white_to_move ? "Checkmate — Black wins!" : "Checkmate — White wins!";
        } else {
            st->status_text = "Draw — Stalemate";
        }
    } else if (st->board.halfmove >= 100) {
        st->game_over = true;
        st->status_text = "Draw — 50-move rule";
    } else {
        bool human_turn = (st->board.white_to_move == st->human_is_white);
        st->status_text = human_turn
            ? (st->board.in_check(st->board.white_to_move) ? "Your turn — CHECK!" : "Your turn")
            : "BitLoop thinking...";
    }
}

static gboolean on_engine_live_idle(gpointer data) {
    auto* pl = static_cast<IdlePayload*>(data);
    PlayState* st = pl->st;
    EngineReply rep = std::move(pl->rep);
    delete pl;
    if (st->closing || !st->thinking || rep.gen != st->gen.load()) return G_SOURCE_REMOVE;
    st->last_reply = std::move(rep);
    std::ostringstream th;
    format_reply_panel(st->last_reply, th);
    gtk_label_set_text(GTK_LABEL(st->lbl_think), th.str().c_str());
    return G_SOURCE_REMOVE;
}

static gboolean on_engine_reply_idle(gpointer data) {
    auto* pl = static_cast<IdlePayload*>(data);
    PlayState* st = pl->st;
    EngineReply rep = std::move(pl->rep);
    delete pl;
    if (st->closing || rep.gen != st->gen.load()) return G_SOURCE_REMOVE;

    st->thinking = false;
    if (rep.ok) {
        Move mv;
        if (st->board.find_uci_move(rep.bestmove, mv)) {
            st->board_hist.push_back(st->board);
            st->board.make_move(mv);
            st->move_hist.push_back(rep.bestmove);
            st->last_engine_move = rep.bestmove;
            st->last_cand_move = (!rep.c1.empty() && rep.c1 != rep.bestmove) ? rep.c1 : rep.c2;
            st->last_reply = std::move(rep);
        } else {
            st->status_text = "Engine returned illegal move: " + rep.bestmove;
        }
    } else {
        st->status_text = "Engine error / stopped.";
    }
    update_status_after_move(st);
    refresh_play_ui(st);
    if (!st->game_over && st->use_search && st->board.white_to_move == st->human_is_white) {
        st->pipe.start_ponder(st->move_hist);
    }
    return G_SOURCE_REMOVE;
}

static void start_engine_turn(PlayState* st) {
    if (st->game_over || st->closing) return;
    if (st->board.white_to_move == st->human_is_white) return;
    st->thinking = true;
    st->selected_sq = -1;
    st->last_reply = EngineReply{};
    st->status_text = "BitLoop thinking...";
    refresh_play_ui(st);

    uint64_t g = st->gen.load();
    std::vector<std::string> moves = st->move_hist;
    std::lock_guard<std::mutex> lk(st->worker_mu);
    if (st->worker.joinable()) st->worker.join();
    st->worker = std::thread([st, moves, g]() {
        EngineReply rep = st->pipe.query_go(moves, g, [st](const EngineReply& cur) {
            if (!st->closing) {
                auto* lp = new IdlePayload{st, cur};
                g_idle_add(on_engine_live_idle, lp);
            }
        });
        if (!st->closing) {
            auto* pl = new IdlePayload{st, std::move(rep)};
            g_idle_add(on_engine_reply_idle, pl);
        }
    });
}

static void start_new_game(PlayState* st) {
    st->gen.fetch_add(1);
    st->pipe.send_stop();
    st->thinking = false;
    st->game_over = false;
    st->board = ChessBoard::startpos();
    st->board_hist.clear();
    st->move_hist.clear();
    st->selected_sq = -1;
    st->last_engine_move.clear();
    st->last_cand_move.clear();
    st->last_reply = EngineReply{};

    if (!st->pipe.start(st->engine_bin, st->model_path, st->elo, st->use_search)) {
        st->status_text = "Failed to start bitloop_engine --uci (" + st->model_path + ")";
        refresh_play_ui(st);
        return;
    }
    update_status_after_move(st);
    refresh_play_ui(st);
    if (!st->human_is_white) start_engine_turn(st);
}

static void draw_arrow(cairo_t* cr, int from_sq, int to_sq, double sq_sz, double ox, double oy,
                       bool flip, double r, double g, double b, double a, double width) {
    auto center = [&](int sq, double& cx, double& cy) {
        int file = sq & 7, rank = sq >> 3;
        int dc = flip ? (7 - file) : file;
        int dr = flip ? rank : (7 - rank);
        cx = ox + (dc + 0.5) * sq_sz;
        cy = oy + (dr + 0.5) * sq_sz;
    };
    double x0, y0, x1, y1;
    center(from_sq, x0, y0);
    center(to_sq, x1, y1);
    double dx = x1 - x0, dy = y1 - y0, len = std::hypot(dx, dy);
    if (len < 1.0) return;
    double ux = dx / len, uy = dy / len;
    double hlen = sq_sz * 0.34, hw = sq_sz * 0.24;
    cairo_set_source_rgba(cr, r, g, b, a);
    cairo_set_line_width(cr, width);
    cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);
    cairo_move_to(cr, x0, y0);
    cairo_line_to(cr, x1 - ux * hlen * 0.7, y1 - uy * hlen * 0.7);
    cairo_stroke(cr);
    cairo_move_to(cr, x1, y1);
    cairo_line_to(cr, x1 - ux * hlen - uy * hw, y1 - uy * hlen + ux * hw);
    cairo_line_to(cr, x1 - ux * hlen + uy * hw, y1 - uy * hlen - ux * hw);
    cairo_close_path(cr);
    cairo_fill(cr);
}

static gboolean on_draw_board(GtkWidget* widget, cairo_t* cr, gpointer user_data) {
    auto* st = static_cast<PlayState*>(user_data);
    int w = gtk_widget_get_allocated_width(widget);
    int h = gtk_widget_get_allocated_height(widget);
    bool flip = !st->human_is_white;

    cairo_set_source_rgb(cr, 0.09, 0.10, 0.12);
    cairo_paint(cr);
    double pad = 24.0;
    st->board_sz = std::max(160.0, std::min(w - 2 * pad, h - 2 * pad));
    st->sq_sz = st->board_sz / 8.0;
    st->ox = (w - st->board_sz) * 0.5;
    st->oy = (h - st->board_sz) * 0.5;

    int lm_f = -1, lm_t = -1;
    if (!st->move_hist.empty()) parse_uci_sq(st->move_hist.back(), lm_f, lm_t);

    for (int dr = 0; dr < 8; ++dr) {
        for (int dc = 0; dc < 8; ++dc) {
            int rank = flip ? dr : (7 - dr);
            int file = flip ? (7 - dc) : dc;
            int sq = rank * 8 + file;
            double x = st->ox + dc * st->sq_sz, y = st->oy + dr * st->sq_sz;
            bool light = ((rank + file) & 1) == 1;
            if (light) cairo_set_source_rgb(cr, 0.85, 0.82, 0.74);
            else       cairo_set_source_rgb(cr, 0.34, 0.45, 0.34);
            cairo_rectangle(cr, x, y, st->sq_sz, st->sq_sz);
            cairo_fill(cr);

            if (sq == lm_f || sq == lm_t) {
                cairo_set_source_rgba(cr, 0.96, 0.84, 0.25, 0.30);
                cairo_rectangle(cr, x, y, st->sq_sz, st->sq_sz);
                cairo_fill(cr);
            }
            if (sq == st->selected_sq) {
                cairo_set_source_rgba(cr, 0.20, 0.65, 0.95, 0.45);
                cairo_rectangle(cr, x, y, st->sq_sz, st->sq_sz);
                cairo_fill(cr);
            }
        }
    }

    // Legal target highlights
    if (st->selected_sq >= 0) {
        for (const auto& m : st->legal_moves) {
            if (m.from != st->selected_sq) continue;
            int rank = m.to >> 3, file = m.to & 7;
            int dc = flip ? (7 - file) : file;
            int dr = flip ? rank : (7 - rank);
            double cx = st->ox + (dc + 0.5) * st->sq_sz;
            double cy = st->oy + (dr + 0.5) * st->sq_sz;
            cairo_set_source_rgba(cr, 0.10, 0.75, 0.95, 0.65);
            if (st->board.sq[m.to]) {
                cairo_set_line_width(cr, 4.0);
                cairo_arc(cr, cx, cy, st->sq_sz * 0.42, 0, 2 * M_PI);
                cairo_stroke(cr);
            } else {
                cairo_arc(cr, cx, cy, st->sq_sz * 0.16, 0, 2 * M_PI);
                cairo_fill(cr);
            }
        }
    }

    cairo_set_source_rgb(cr, 0.25, 0.28, 0.34);
    cairo_set_line_width(cr, 2.0);
    cairo_rectangle(cr, st->ox, st->oy, st->board_sz, st->board_sz);
    cairo_stroke(cr);

    PangoLayout* layout = pango_cairo_create_layout(cr);
    PangoFontDescription* cf = pango_font_description_new();
    pango_font_description_set_family(cf, "Sans");
    pango_font_description_set_absolute_size(cf, std::max(10.0, st->sq_sz * 0.20) * PANGO_SCALE);
    pango_font_description_set_weight(cf, PANGO_WEIGHT_BOLD);
    pango_layout_set_font_description(layout, cf);
    cairo_set_source_rgb(cr, 0.72, 0.75, 0.80);
    for (int i = 0; i < 8; ++i) {
        char fs[2] = {char('a' + (flip ? (7 - i) : i)), 0};
        pango_layout_set_text(layout, fs, -1);
        int tw, th; pango_layout_get_pixel_size(layout, &tw, &th);
        cairo_move_to(cr, st->ox + (i + 0.5) * st->sq_sz - tw * 0.5, st->oy + st->board_sz + 3);
        pango_cairo_show_layout(cr, layout);

        char rs[2] = {char('1' + (flip ? i : (7 - i))), 0};
        pango_layout_set_text(layout, rs, -1);
        pango_layout_get_pixel_size(layout, &tw, &th);
        cairo_move_to(cr, st->ox - tw - 6, st->oy + (i + 0.5) * st->sq_sz - th * 0.5);
        pango_cairo_show_layout(cr, layout);
    }
    pango_font_description_free(cf);

    PangoFontDescription* pf = pango_font_description_new();
    pango_font_description_set_family(pf, "Noto Sans Symbols2, DejaVu Sans, Sans");
    pango_font_description_set_absolute_size(pf, st->sq_sz * 0.76 * PANGO_SCALE);
    pango_layout_set_font_description(layout, pf);
    for (int dr = 0; dr < 8; ++dr) {
        for (int dc = 0; dc < 8; ++dc) {
            int rank = flip ? dr : (7 - dr);
            int file = flip ? (7 - dc) : dc;
            uint8_t p = st->board.sq[rank * 8 + file];
            if (!p) continue;
            pango_layout_set_text(layout, piece_glyph(p), -1);
            int tw, th; pango_layout_get_pixel_size(layout, &tw, &th);
            double px = st->ox + (dc + 0.5) * st->sq_sz - tw * 0.5;
            double py = st->oy + (dr + 0.5) * st->sq_sz - th * 0.5;
            if (ChessBoard::is_white(p)) {
                cairo_set_source_rgba(cr, 0.0, 0.0, 0.0, 0.55);
                cairo_move_to(cr, px + 1.0, py + 1.5);
                pango_cairo_show_layout(cr, layout);
                cairo_set_source_rgb(cr, 0.99, 0.99, 0.97);
            } else {
                cairo_set_source_rgb(cr, 0.08, 0.08, 0.10);
            }
            cairo_move_to(cr, px, py);
            pango_cairo_show_layout(cr, layout);
        }
    }
    pango_font_description_free(pf);
    g_object_unref(layout);

    // Amber <CAND> arrow underneath, emerald bestmove arrow on top
    int cf_sq, ct_sq, bf_sq, bt_sq;
    if (!st->last_cand_move.empty() && parse_uci_sq(st->last_cand_move, cf_sq, ct_sq)) {
        draw_arrow(cr, cf_sq, ct_sq, st->sq_sz, st->ox, st->oy, flip, 0.95, 0.62, 0.12, 0.72, st->sq_sz * 0.11);
    }
    if (!st->last_engine_move.empty() && parse_uci_sq(st->last_engine_move, bf_sq, bt_sq)) {
        draw_arrow(cr, bf_sq, bt_sq, st->sq_sz, st->ox, st->oy, flip, 0.13, 0.78, 0.42, 0.85, st->sq_sz * 0.13);
    }
    return FALSE;
}

static uint8_t ask_promotion(GtkWindow* parent) {
    GtkWidget* dlg = gtk_dialog_new_with_buttons(
        "Promote pawn", parent, GTK_DIALOG_MODAL,
        "Queen", 5, "Rook", 4, "Bishop", 3, "Knight", 2, nullptr);
    int r = gtk_dialog_run(GTK_DIALOG(dlg));
    gtk_widget_destroy(dlg);
    return (r >= 2 && r <= 5) ? static_cast<uint8_t>(r) : uint8_t(5);
}

static gboolean on_board_click(GtkWidget*, GdkEventButton* ev, gpointer user_data) {
    auto* st = static_cast<PlayState*>(user_data);
    if (st->thinking || st->game_over || st->board.white_to_move != st->human_is_white) return TRUE;
    int dc = static_cast<int>(std::floor((ev->x - st->ox) / st->sq_sz));
    int dr = static_cast<int>(std::floor((ev->y - st->oy) / st->sq_sz));
    if (dc < 0 || dc > 7 || dr < 0 || dr > 7) return TRUE;
    bool flip = !st->human_is_white;
    int sq = (flip ? dr : (7 - dr)) * 8 + (flip ? (7 - dc) : dc);

    if (st->selected_sq >= 0) {
        std::vector<Move> matches;
        for (const auto& m : st->legal_moves) {
            if (m.from == st->selected_sq && m.to == sq) matches.push_back(m);
        }
        if (!matches.empty()) {
            Move chosen = matches[0];
            if (matches.size() > 1) {
                uint8_t p = ask_promotion(GTK_WINDOW(st->window));
                for (const auto& m : matches) if (m.promo == p) { chosen = m; break; }
            }
            st->board_hist.push_back(st->board);
            st->board.make_move(chosen);
            st->move_hist.push_back(chosen.to_uci());
            st->selected_sq = -1;
            update_status_after_move(st);
            refresh_play_ui(st);
            start_engine_turn(st);
            return TRUE;
        }
    }
    uint8_t pc = st->board.sq[sq];
    if (pc && ChessBoard::is_color(pc, st->human_is_white)) st->selected_sq = sq;
    else st->selected_sq = -1;
    gtk_widget_queue_draw(st->board_area);
    return TRUE;
}

static void on_new_game(GtkWidget*, gpointer user_data) {
    auto* st = static_cast<PlayState*>(user_data);
    st->human_is_white = (gtk_combo_box_get_active(GTK_COMBO_BOX(st->combo_color)) == 0);
    const char* elo_s = gtk_combo_box_text_get_active_text(GTK_COMBO_BOX_TEXT(st->combo_elo));
    if (elo_s) { st->elo = std::atoi(elo_s); g_free(const_cast<char*>(elo_s)); }
    st->use_search = gtk_toggle_button_get_active(GTK_TOGGLE_BUTTON(st->chk_search)) != FALSE;
    start_new_game(st);
}

static void on_undo(GtkWidget*, gpointer user_data) {
    auto* st = static_cast<PlayState*>(user_data);
    if (st->board_hist.empty()) return;
    st->gen.fetch_add(1);
    st->pipe.send_stop();
    st->thinking = false;
    st->game_over = false;
    int pops = (st->board.white_to_move == st->human_is_white && st->board_hist.size() >= 2) ? 2 : 1;
    for (int i = 0; i < pops && !st->board_hist.empty(); ++i) {
        st->board = st->board_hist.back();
        st->board_hist.pop_back();
        st->move_hist.pop_back();
    }
    st->selected_sq = -1;
    st->last_engine_move.clear();
    st->last_cand_move.clear();
    update_status_after_move(st);
    refresh_play_ui(st);
}

static int run_headless_check(const std::string& engine_bin, const std::string& model_path) {
    UciPipe pipe;
    if (!pipe.start(engine_bin, model_path, 2500, true)) {
        std::cerr << "FAIL: could not start UCI pipe: " << engine_bin << " --uci " << model_path << "\n";
        return 1;
    }
    ChessBoard b = ChessBoard::startpos();
    std::vector<std::string> moves;
    for (int turn = 0; turn < 2; ++turn) {
        std::string hm = (turn == 0) ? "e2e4" : "g1f3";
        Move mv;
        if (!b.find_uci_move(hm, mv)) {
            auto lg = b.generate_legal();
            if (lg.empty()) return 1;
            mv = lg[0];
            hm = mv.to_uci();
        }
        b.make_move(mv);
        moves.push_back(hm);

        EngineReply rep = pipe.query_go(moves, static_cast<uint64_t>(turn + 1));
        Move emv;
        if (!rep.ok || !b.find_uci_move(rep.bestmove, emv)) {
            std::cerr << "FAIL: turn " << (turn + 1) << " invalid engine reply: " << rep.bestmove << "\n";
            return 1;
        }
        b.make_move(emv);
        moves.push_back(rep.bestmove);
        std::cout << "Turn " << (turn + 1) << ": human=" << hm << " engine=" << rep.bestmove
                  << " (nodes=" << rep.nodes << ", " << rep.time_ms << "ms) " << rep.thinking_raw << "\n";
    }
    pipe.stop();
    std::cout << "play_gui --check: PASS\n";
    return 0;
}

int main(int argc, char** argv) {
    std::string engine_bin = resolve_engine_bin(argc > 0 ? argv[0] : nullptr);
    std::string model_path = "best_chess_v5.bl15";
    bool check_mode = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--check") check_mode = true;
        else model_path = a;
    }
    if (check_mode) return run_headless_check(engine_bin, model_path);

    gtk_init(&argc, &argv);
    auto* st = new PlayState();
    st->engine_bin = engine_bin;
    st->model_path = model_path;

    // Dark theme CSS
    GtkCssProvider* css = gtk_css_provider_new();
    gtk_css_provider_load_from_data(css,
        "window { background-color: #171a20; color: #e2e6ed; }"
        "label { color: #e2e6ed; }"
        ".mono { font-family: monospace; font-size: 12px; color: #cfd8e3; }"
        ".card { background-color: #20242c; border-radius: 6px; padding: 10px; }", -1, nullptr);
    gtk_style_context_add_provider_for_screen(gdk_screen_get_default(),
        GTK_STYLE_PROVIDER(css), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_object_unref(css);

    st->window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(st->window), "BitLoop-Chess Play");
    gtk_window_set_default_size(GTK_WINDOW(st->window), 980, 640);
    g_signal_connect(st->window, "destroy", G_CALLBACK(gtk_main_quit), nullptr);

    GtkWidget* root = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(root), 12);
    gtk_container_add(GTK_CONTAINER(st->window), root);

    st->board_area = gtk_drawing_area_new();
    gtk_widget_set_size_request(st->board_area, 560, 560);
    gtk_widget_add_events(st->board_area, GDK_BUTTON_PRESS_MASK);
    g_signal_connect(st->board_area, "draw", G_CALLBACK(on_draw_board), st);
    g_signal_connect(st->board_area, "button-press-event", G_CALLBACK(on_board_click), st);
    gtk_box_pack_start(GTK_BOX(root), st->board_area, TRUE, TRUE, 0);

    GtkWidget* side = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_widget_set_size_request(side, 360, -1);
    gtk_box_pack_start(GTK_BOX(root), side, FALSE, FALSE, 0);

    // Controls
    GtkWidget* ctrl = gtk_grid_new();
    gtk_grid_set_row_spacing(GTK_GRID(ctrl), 6);
    gtk_grid_set_column_spacing(GTK_GRID(ctrl), 8);
    gtk_style_context_add_class(gtk_widget_get_style_context(ctrl), "card");
    gtk_box_pack_start(GTK_BOX(side), ctrl, FALSE, FALSE, 0);

    st->combo_color = gtk_combo_box_text_new();
    gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(st->combo_color), "White");
    gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(st->combo_color), "Black");
    gtk_combo_box_set_active(GTK_COMBO_BOX(st->combo_color), 0);

    st->combo_elo = gtk_combo_box_text_new();
    for (const char* e : {"600", "900", "1200", "1500", "2000", "2500"}) {
        gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(st->combo_elo), e);
    }
    gtk_combo_box_set_active(GTK_COMBO_BOX(st->combo_elo), 5);

    st->chk_search = gtk_check_button_new_with_label("PUCT Search");
    gtk_toggle_button_set_active(GTK_TOGGLE_BUTTON(st->chk_search), TRUE);

    GtkWidget* btn_new = gtk_button_new_with_label("New Game");
    GtkWidget* btn_undo = gtk_button_new_with_label("Undo");
    g_signal_connect(btn_new, "clicked", G_CALLBACK(on_new_game), st);
    g_signal_connect(btn_undo, "clicked", G_CALLBACK(on_undo), st);

    gtk_grid_attach(GTK_GRID(ctrl), gtk_label_new("Play as:"), 0, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(ctrl), st->combo_color, 1, 0, 1, 1);
    gtk_grid_attach(GTK_GRID(ctrl), gtk_label_new("Elo:"), 0, 1, 1, 1);
    gtk_grid_attach(GTK_GRID(ctrl), st->combo_elo, 1, 1, 1, 1);
    gtk_grid_attach(GTK_GRID(ctrl), st->chk_search, 0, 2, 2, 1);
    gtk_grid_attach(GTK_GRID(ctrl), btn_new, 0, 3, 1, 1);
    gtk_grid_attach(GTK_GRID(ctrl), btn_undo, 1, 3, 1, 1);

    st->lbl_status = gtk_label_new("Starting...");
    gtk_label_set_xalign(GTK_LABEL(st->lbl_status), 0.0f);
    gtk_box_pack_start(GTK_BOX(side), st->lbl_status, FALSE, FALSE, 0);

    st->lbl_think = gtk_label_new("");
    gtk_label_set_xalign(GTK_LABEL(st->lbl_think), 0.0f);
    gtk_label_set_line_wrap(GTK_LABEL(st->lbl_think), TRUE);
    gtk_style_context_add_class(gtk_widget_get_style_context(st->lbl_think), "mono");
    gtk_style_context_add_class(gtk_widget_get_style_context(st->lbl_think), "card");
    gtk_box_pack_start(GTK_BOX(side), st->lbl_think, FALSE, FALSE, 0);

    st->lbl_moves = gtk_label_new("");
    gtk_label_set_xalign(GTK_LABEL(st->lbl_moves), 0.0f);
    gtk_label_set_yalign(GTK_LABEL(st->lbl_moves), 0.0f);
    gtk_label_set_line_wrap(GTK_LABEL(st->lbl_moves), TRUE);
    gtk_style_context_add_class(gtk_widget_get_style_context(st->lbl_moves), "mono");
    gtk_style_context_add_class(gtk_widget_get_style_context(st->lbl_moves), "card");
    gtk_box_pack_start(GTK_BOX(side), st->lbl_moves, TRUE, TRUE, 0);

    gtk_widget_show_all(st->window);
    start_new_game(st);
    gtk_main();
    delete st;
    return 0;
}
