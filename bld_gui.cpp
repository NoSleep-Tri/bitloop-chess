// bld_gui.cpp — Native GTK3 + Cairo/Pango desktop viewer for BL-Lang 96-token .bld datasets
// No web, no Python. Works natively on Wayland and X11.
//
// Compile:
//   g++ -O3 -std=c++17 -Wall -Wextra bld_gui.cpp -o bld_gui $(pkg-config --cflags --libs gtk+-3.0) -pthread
// Run:
//   ./bld_gui [chess_val.bld]

#include "bl_lang.hpp"
#include <gtk/gtk.h>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace bitloop;

struct AppState {
    std::string path;
    std::vector<BldSample> samples;
    std::vector<size_t> filtered;
    int elo_filter = -1; // -1 = ALL, 0..6 = E600..E2500+
    size_t pos = 0;      // index into filtered
    std::mt19937 rng{42};

    GtkWidget* window = nullptr;
    GtkWidget* board_area = nullptr;
    GtkWidget* lbl_file = nullptr;
    GtkWidget* lbl_idx = nullptr;
    GtkWidget* lbl_meta = nullptr;
    GtkWidget* lbl_think = nullptr;
    GtkWidget* lbl_stats = nullptr;
    GtkWidget* entry_jump = nullptr;
    GtkWidget* combo_elo = nullptr;

    std::string stats_text;
    bool updating_ui = false;
};

static const char* piece_glyph(uint8_t p) {
    static constexpr const char* kGlyph[13] = {
        "",
        "\u2659", "\u2658", "\u2657", "\u2656", "\u2655", "\u2654", // WP..WK
        "\u265F", "\u265E", "\u265D", "\u265C", "\u265B", "\u265A"  // BP..BK
    };
    return (p <= 12) ? kGlyph[p] : "";
}

static std::string compute_stats(const std::vector<BldSample>& samples) {
    std::array<size_t, 7> elo{};
    std::array<size_t, 5> tbin{};
    size_t threats = 0, c1_hit = 0, c2_hit = 0, forced = 0;
    for (const auto& s : samples) {
        int ei = int(s.tokens[70]) - int(tok::ELO_BASE);
        int ti = int(s.tokens[78]) - int(tok::T_BASE);
        if (ei >= 0 && ei < 7) ++elo[ei];
        if (ti >= 0 && ti < 5) ++tbin[ti];
        if (s.tokens[81] >= tok::THREAT_BASE && s.tokens[81] < tok::THREAT_NONE) ++threats;
        uint16_t m1 = s.tokens[tok::MOVE_TGT_IDX];
        if (s.tokens[83] == s.tokens[84]) ++forced;
        else if (s.tokens[83] == m1) ++c1_hit;
        else if (s.tokens[84] == m1) ++c2_hit;
    }
    size_t N = samples.size();
    auto pct = [&](size_t v) { return N ? (100.0 * double(v) / double(N)) : 0.0; };
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1);
    oss << "Samples: " << N << "  (" << (sizeof(BldSample)) << " B/sample)\n"
        << "Threat:  " << threats << " (" << pct(threats) << "%)\n"
        << "CAND:    m1=c1 " << c1_hit << " | m1=c2 " << c2_hit << " | forced " << forced << "\n"
        << "ELO:     E600=" << elo[0] << "  E900=" << elo[1] << "  E2500+=" << elo[6] << "\n"
        << "TIME:    INST=" << tbin[0] << "  FAST=" << tbin[1] << "  MED=" << tbin[2]
        << "  LONG=" << tbin[3] << "  DEEP=" << tbin[4];
    return oss.str();
}

static void rebuild_filter(AppState* st) {
    st->filtered.clear();
    for (size_t i = 0; i < st->samples.size(); ++i) {
        if (st->elo_filter < 0 || int(st->samples[i].tokens[70]) - int(tok::ELO_BASE) == st->elo_filter) {
            st->filtered.push_back(i);
        }
    }
    st->pos = 0;
}

static void refresh_ui(AppState* st) {
    if (!st->window) return;
    st->updating_ui = true;
    gtk_label_set_text(GTK_LABEL(st->lbl_file), st->path.empty() ? "(no file loaded)" : st->path.c_str());
    gtk_label_set_text(GTK_LABEL(st->lbl_stats), st->stats_text.c_str());

    if (st->filtered.empty()) {
        gtk_label_set_text(GTK_LABEL(st->lbl_idx), "0 / 0");
        gtk_label_set_text(GTK_LABEL(st->lbl_meta), "No matching samples.");
        gtk_label_set_text(GTK_LABEL(st->lbl_think), "");
        gtk_widget_queue_draw(st->board_area);
        st->updating_ui = false;
        return;
    }

    size_t raw_idx = st->filtered[st->pos];
    const auto& s = st->samples[raw_idx];
    ChessBoard b;
    b.from_input_tokens(s.tokens);

    std::string cas;
    if (b.castling & 1) cas += 'K';
    if (b.castling & 2) cas += 'Q';
    if (b.castling & 4) cas += 'k';
    if (b.castling & 8) cas += 'q';
    if (cas.empty()) cas = "-";

    Move mv;
    std::string m1_uci = tok::move_vocab().decode(s.tokens[tok::MOVE_TGT_IDX]);
    bool legal = !m1_uci.empty() && b.find_uci_move(m1_uci, mv);

    std::ostringstream idx_s;
    idx_s << (st->pos + 1) << " / " << st->filtered.size() << "   (raw #" << raw_idx << ")";
    gtk_label_set_text(GTK_LABEL(st->lbl_idx), idx_s.str().c_str());

    std::ostringstream meta;
    meta << "Turn:    " << (b.white_to_move ? "White" : "Black")
         << "   Castle: " << cas
         << "   EP: " << tok::token_name(s.tokens[69]) << "\n"
         << "Elo:     " << tok::token_name(s.tokens[70])
         << "   Clock: " << tok::token_name(s.tokens[71]) << "\n"
         << "Last4:   " << tok::token_name(s.tokens[73]) << "  "
                        << tok::token_name(s.tokens[74]) << "  "
                        << tok::token_name(s.tokens[75]) << "  "
                        << tok::token_name(s.tokens[76]) << "\n"
         << "Status:  m1 = " << (m1_uci.empty() ? "?" : m1_uci)
         << (legal ? "  [LEGAL]" : "  [ILLEGAL]");
    gtk_label_set_text(GTK_LABEL(st->lbl_meta), meta.str().c_str());

    std::ostringstream th;
    th << "<thinking>\n"
       << "  TIME/LOOP : " << tok::token_name(s.tokens[78]) << "  " << tok::token_name(s.tokens[79]) << "\n"
       << "  TAG       : " << tok::token_name(s.tokens[80]) << "\n"
       << "  THREAT    : " << tok::token_name(s.tokens[81]) << "\n"
       << "  CAND      : c1=" << tok::token_name(s.tokens[83]) << "  c2=" << tok::token_name(s.tokens[84]) << "\n"
       << "  EVAL      : " << tok::token_name(s.tokens[85]) << "\n"
       << "  PV        : " << tok::token_name(s.tokens[87]) << " "
                           << tok::token_name(s.tokens[88]) << " "
                           << tok::token_name(s.tokens[89]) << " "
                           << tok::token_name(s.tokens[90]) << "\n"
       << "</thinking>\n"
       << "<MOVE> " << tok::token_name(s.tokens[93]) << "  " << tok::token_name(s.tokens[94]);
    gtk_label_set_text(GTK_LABEL(st->lbl_think), th.str().c_str());

    std::string jump_str = std::to_string(st->pos + 1);
    gtk_entry_set_text(GTK_ENTRY(st->entry_jump), jump_str.c_str());
    gtk_widget_queue_draw(st->board_area);
    st->updating_ui = false;
}

static bool parse_uci_sq(const std::string& uci, int& from_sq, int& to_sq) {
    if (uci.size() < 4) return false;
    int fc = uci[0] - 'a', fr = uci[1] - '1', tc = uci[2] - 'a', tr = uci[3] - '1';
    if (fc < 0 || fc > 7 || fr < 0 || fr > 7 || tc < 0 || tc > 7 || tr < 0 || tr > 7) return false;
    from_sq = fr * 8 + fc;
    to_sq = tr * 8 + tc;
    return true;
}

static void draw_arrow(cairo_t* cr, int from_sq, int to_sq, double sq_sz,
                       double ox, double oy, double r, double g, double b, double a, double width) {
    auto center = [&](int sq, double& cx, double& cy) {
        int file = sq & 7, rank = sq >> 3;
        cx = ox + (file + 0.5) * sq_sz;
        cy = oy + (7 - rank + 0.5) * sq_sz;
    };
    double x0, y0, x1, y1;
    center(from_sq, x0, y0);
    center(to_sq, x1, y1);
    double dx = x1 - x0, dy = y1 - y0;
    double len = std::hypot(dx, dy);
    if (len < 1.0) return;
    double ux = dx / len, uy = dy / len;
    double head_len = sq_sz * 0.34, head_w = sq_sz * 0.24;
    double ex = x1 - ux * head_len * 0.7, ey = y1 - uy * head_len * 0.7;

    cairo_set_source_rgba(cr, r, g, b, a);
    cairo_set_line_width(cr, width);
    cairo_set_line_cap(cr, CAIRO_LINE_CAP_ROUND);
    cairo_move_to(cr, x0, y0);
    cairo_line_to(cr, ex, ey);
    cairo_stroke(cr);

    cairo_move_to(cr, x1, y1);
    cairo_line_to(cr, x1 - ux * head_len - uy * head_w, y1 - uy * head_len + ux * head_w);
    cairo_line_to(cr, x1 - ux * head_len + uy * head_w, y1 - uy * head_len - ux * head_w);
    cairo_close_path(cr);
    cairo_fill(cr);
}

static gboolean on_draw_board(GtkWidget* widget, cairo_t* cr, gpointer user_data) {
    auto* st = static_cast<AppState*>(user_data);
    int w = gtk_widget_get_allocated_width(widget);
    int h = gtk_widget_get_allocated_height(widget);

    cairo_set_source_rgb(cr, 0.09, 0.10, 0.12);
    cairo_paint(cr);

    double pad = 22.0;
    double board_sz = std::max(160.0, std::min(w - 2 * pad, h - 2 * pad));
    double sq_sz = board_sz / 8.0;
    double ox = (w - board_sz) * 0.5;
    double oy = (h - board_sz) * 0.5;

    ChessBoard b;
    int threat_sq = -1;
    std::string m1_uci, alt_uci;
    int m1_f = -1, m1_t = -1;
    if (!st->filtered.empty()) {
        const auto& s = st->samples[st->filtered[st->pos]];
        b.from_input_tokens(s.tokens);
        if (s.tokens[81] >= tok::THREAT_BASE && s.tokens[81] < tok::THREAT_NONE) {
            threat_sq = int(s.tokens[81]) - int(tok::THREAT_BASE);
        }
        m1_uci = tok::move_vocab().decode(s.tokens[tok::MOVE_TGT_IDX]);
        parse_uci_sq(m1_uci, m1_f, m1_t);
        uint16_t alt_tok = (s.tokens[83] == s.tokens[tok::MOVE_TGT_IDX]) ? s.tokens[84] : s.tokens[83];
        if (alt_tok != s.tokens[tok::MOVE_TGT_IDX]) alt_uci = tok::move_vocab().decode(alt_tok);
    }

    // Squares
    for (int r = 7; r >= 0; --r) {
        for (int c = 0; c < 8; ++c) {
            int sq = r * 8 + c;
            double x = ox + c * sq_sz, y = oy + (7 - r) * sq_sz;
            bool light = ((r + c) & 1) == 1;
            if (light) cairo_set_source_rgb(cr, 0.87, 0.83, 0.74);
            else       cairo_set_source_rgb(cr, 0.48, 0.60, 0.40);
            cairo_rectangle(cr, x, y, sq_sz, sq_sz);
            cairo_fill(cr);

            if (sq == m1_f || sq == m1_t) {
                cairo_set_source_rgba(cr, 0.96, 0.84, 0.25, 0.34);
                cairo_rectangle(cr, x, y, sq_sz, sq_sz);
                cairo_fill(cr);
            }
            if (sq == threat_sq) {
                cairo_set_source_rgba(cr, 0.90, 0.20, 0.20, 0.45);
                cairo_rectangle(cr, x, y, sq_sz, sq_sz);
                cairo_fill(cr);
                cairo_set_source_rgba(cr, 0.95, 0.15, 0.15, 0.95);
                cairo_set_line_width(cr, 3.0);
                cairo_rectangle(cr, x + 1.5, y + 1.5, sq_sz - 3.0, sq_sz - 3.0);
                cairo_stroke(cr);
            }
        }
    }

    // Board border + coordinates
    cairo_set_source_rgb(cr, 0.25, 0.27, 0.32);
    cairo_set_line_width(cr, 2.0);
    cairo_rectangle(cr, ox, oy, board_sz, board_sz);
    cairo_stroke(cr);

    PangoLayout* layout = pango_cairo_create_layout(cr);
    PangoFontDescription* coord_font = pango_font_description_new();
    pango_font_description_set_family(coord_font, "Sans");
    pango_font_description_set_absolute_size(coord_font, std::max(10.0, sq_sz * 0.20) * PANGO_SCALE);
    pango_font_description_set_weight(coord_font, PANGO_WEIGHT_BOLD);
    pango_layout_set_font_description(layout, coord_font);
    cairo_set_source_rgb(cr, 0.72, 0.75, 0.80);
    for (int i = 0; i < 8; ++i) {
        char fs[2] = {char('a' + i), 0};
        pango_layout_set_text(layout, fs, -1);
        int tw, th; pango_layout_get_pixel_size(layout, &tw, &th);
        cairo_move_to(cr, ox + (i + 0.5) * sq_sz - tw * 0.5, oy + board_sz + 3);
        pango_cairo_show_layout(cr, layout);

        char rs[2] = {char('1' + i), 0};
        pango_layout_set_text(layout, rs, -1);
        pango_layout_get_pixel_size(layout, &tw, &th);
        cairo_move_to(cr, ox - tw - 6, oy + (7 - i + 0.5) * sq_sz - th * 0.5);
        pango_cairo_show_layout(cr, layout);
    }
    pango_font_description_free(coord_font);

    // Pieces via Pango (automatic Unicode fallback)
    PangoFontDescription* pfont = pango_font_description_new();
    pango_font_description_set_family(pfont, "Noto Sans Symbols2, DejaVu Sans, Sans");
    pango_font_description_set_absolute_size(pfont, sq_sz * 0.76 * PANGO_SCALE);
    pango_layout_set_font_description(layout, pfont);
    for (int r = 7; r >= 0; --r) {
        for (int c = 0; c < 8; ++c) {
            uint8_t p = b.sq[r * 8 + c];
            if (!p) continue;
            pango_layout_set_text(layout, piece_glyph(p), -1);
            int tw, th; pango_layout_get_pixel_size(layout, &tw, &th);
            double px = ox + (c + 0.5) * sq_sz - tw * 0.5;
            double py = oy + (7 - r + 0.5) * sq_sz - th * 0.5;
            if (ChessBoard::is_white(p)) {
                cairo_set_source_rgba(cr, 0.0, 0.0, 0.0, 0.55);
                cairo_move_to(cr, px + 1.0, py + 1.5);
                pango_cairo_show_layout(cr, layout);
                cairo_set_source_rgb(cr, 0.99, 0.99, 0.97);
            } else {
                cairo_set_source_rgb(cr, 0.09, 0.09, 0.11);
            }
            cairo_move_to(cr, px, py);
            pango_cairo_show_layout(cr, layout);
        }
    }
    pango_font_description_free(pfont);
    g_object_unref(layout);

    // Candidate arrow (amber) underneath, played move arrow m1 (emerald) on top
    int af, at;
    if (!alt_uci.empty() && parse_uci_sq(alt_uci, af, at)) {
        draw_arrow(cr, af, at, sq_sz, ox, oy, 0.95, 0.62, 0.12, 0.72, sq_sz * 0.11);
    }
    if (m1_f >= 0 && m1_t >= 0) {
        draw_arrow(cr, m1_f, m1_t, sq_sz, ox, oy, 0.13, 0.72, 0.40, 0.85, sq_sz * 0.13);
    }
    return FALSE;
}

static bool open_bld(AppState* st, const std::string& path) {
    std::vector<BldSample> loaded;
    if (!load_bld(path, loaded)) return false;
    st->path = path;
    st->samples = std::move(loaded);
    st->stats_text = compute_stats(st->samples);
    rebuild_filter(st);
    refresh_ui(st);
    return true;
}

static void on_prev(GtkWidget*, gpointer data) {
    auto* st = static_cast<AppState*>(data);
    if (st->filtered.empty()) return;
    st->pos = (st->pos == 0) ? (st->filtered.size() - 1) : (st->pos - 1);
    refresh_ui(st);
}

static void on_next(GtkWidget*, gpointer data) {
    auto* st = static_cast<AppState*>(data);
    if (st->filtered.empty()) return;
    st->pos = (st->pos + 1) % st->filtered.size();
    refresh_ui(st);
}

static void on_random(GtkWidget*, gpointer data) {
    auto* st = static_cast<AppState*>(data);
    if (st->filtered.empty()) return;
    std::uniform_int_distribution<size_t> dist(0, st->filtered.size() - 1);
    st->pos = dist(st->rng);
    refresh_ui(st);
}

static void on_jump(GtkWidget*, gpointer data) {
    auto* st = static_cast<AppState*>(data);
    if (st->filtered.empty()) return;
    long long v = std::atoll(gtk_entry_get_text(GTK_ENTRY(st->entry_jump)));
    if (v < 1) v = 1;
    if (size_t(v) > st->filtered.size()) v = static_cast<long long>(st->filtered.size());
    st->pos = size_t(v - 1);
    refresh_ui(st);
}

static void on_elo_changed(GtkWidget* combo, gpointer data) {
    auto* st = static_cast<AppState*>(data);
    if (st->updating_ui) return;
    int active = gtk_combo_box_get_active(GTK_COMBO_BOX(combo));
    st->elo_filter = active - 1;
    rebuild_filter(st);
    refresh_ui(st);
}

static void on_open_clicked(GtkWidget*, gpointer data) {
    auto* st = static_cast<AppState*>(data);
    GtkWidget* dlg = gtk_file_chooser_dialog_new(
        "Open BL-Lang .bld Dataset", GTK_WINDOW(st->window),
        GTK_FILE_CHOOSER_ACTION_OPEN,
        "_Cancel", GTK_RESPONSE_CANCEL, "_Open", GTK_RESPONSE_ACCEPT, nullptr);
    GtkFileFilter* flt = gtk_file_filter_new();
    gtk_file_filter_set_name(flt, "BLD Datasets (*.bld)");
    gtk_file_filter_add_pattern(flt, "*.bld");
    gtk_file_chooser_add_filter(GTK_FILE_CHOOSER(dlg), flt);
    if (gtk_dialog_run(GTK_DIALOG(dlg)) == GTK_RESPONSE_ACCEPT) {
        char* fn = gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(dlg));
        if (fn) { open_bld(st, fn); g_free(fn); }
    }
    gtk_widget_destroy(dlg);
}

static gboolean on_key_press(GtkWidget*, GdkEventKey* ev, gpointer data) {
    auto* st = static_cast<AppState*>(data);
    if (ev->keyval == GDK_KEY_Left || ev->keyval == GDK_KEY_h) { on_prev(nullptr, st); return TRUE; }
    if (ev->keyval == GDK_KEY_Right || ev->keyval == GDK_KEY_l || ev->keyval == GDK_KEY_space) { on_next(nullptr, st); return TRUE; }
    if (ev->keyval == GDK_KEY_r) { on_random(nullptr, st); return TRUE; }
    if (ev->keyval == GDK_KEY_Escape || ev->keyval == GDK_KEY_q) { gtk_main_quit(); return TRUE; }
    return FALSE;
}

static GtkWidget* make_mono_label(const char* css_cls) {
    GtkWidget* lbl = gtk_label_new("");
    gtk_label_set_xalign(GTK_LABEL(lbl), 0.0f);
    gtk_label_set_selectable(GTK_LABEL(lbl), TRUE);
    gtk_label_set_line_wrap(GTK_LABEL(lbl), TRUE);
    gtk_style_context_add_class(gtk_widget_get_style_context(lbl), css_cls);
    return lbl;
}

int main(int argc, char** argv) {
    bool check_only = false;
    std::string init_path;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--check") check_only = true;
        else init_path = a;
    }

    if (check_only) {
        AppState st;
        if (init_path.empty() || !load_bld(init_path, st.samples)) {
            std::cerr << "bld_gui --check: failed to load " << init_path << "\n";
            return 1;
        }
        std::cout << "bld_gui --check PASS\n" << compute_stats(st.samples) << "\n";
        return 0;
    }

    gtk_init(&argc, &argv);
    AppState st;

    GtkCssProvider* css = gtk_css_provider_new();
    const char* style =
        "window { background-color: #17191f; color: #e2e6ef; }"
        ".card { background-color: #21242d; border: 1px solid #303442; border-radius: 8px; padding: 10px; }"
        ".mono { font-family: monospace; font-size: 13px; color: #d8deea; }"
        ".think { font-family: monospace; font-size: 13px; color: #8ad6a3; }"
        ".stats { font-family: monospace; font-size: 12px; color: #a7b0c2; }"
        ".title { font-weight: bold; font-size: 14px; color: #f0f3f8; }"
        "button { background: #2c313d; color: #eef1f7; border: 1px solid #3d4354; border-radius: 6px; padding: 6px 12px; }"
        "button:hover { background: #383e4d; }"
        "entry { background: #14161c; color: #eef1f7; border: 1px solid #3d4354; border-radius: 6px; padding: 4px 8px; }";
    gtk_css_provider_load_from_data(css, style, -1, nullptr);
    gtk_style_context_add_provider_for_screen(
        gdk_screen_get_default(), GTK_STYLE_PROVIDER(css), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    g_object_unref(css);

    st.window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(st.window), "BitLoop-Chess BLD Inspector");
    gtk_window_set_default_size(GTK_WINDOW(st.window), 1080, 660);
    g_signal_connect(st.window, "destroy", G_CALLBACK(gtk_main_quit), nullptr);
    g_signal_connect(st.window, "key-press-event", G_CALLBACK(on_key_press), &st);

    GtkWidget* root = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 14);
    gtk_container_set_border_width(GTK_CONTAINER(root), 12);
    gtk_container_add(GTK_CONTAINER(st.window), root);

    // Left: 8x8 Board canvas
    st.board_area = gtk_drawing_area_new();
    gtk_widget_set_size_request(st.board_area, 560, 560);
    gtk_widget_set_hexpand(st.board_area, TRUE);
    gtk_widget_set_vexpand(st.board_area, TRUE);
    g_signal_connect(st.board_area, "draw", G_CALLBACK(on_draw_board), &st);
    gtk_box_pack_start(GTK_BOX(root), st.board_area, TRUE, TRUE, 0);

    // Right: controls + metadata + <thinking> + stats
    GtkWidget* right = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_widget_set_size_request(right, 440, -1);
    gtk_box_pack_start(GTK_BOX(root), right, FALSE, TRUE, 0);

    // File row
    GtkWidget* file_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    GtkWidget* btn_open = gtk_button_new_with_label("Open .bld");
    g_signal_connect(btn_open, "clicked", G_CALLBACK(on_open_clicked), &st);
    st.lbl_file = gtk_label_new("(no file)");
    gtk_label_set_ellipsize(GTK_LABEL(st.lbl_file), PANGO_ELLIPSIZE_START);
    gtk_label_set_xalign(GTK_LABEL(st.lbl_file), 0.0f);
    gtk_box_pack_start(GTK_BOX(file_row), btn_open, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(file_row), st.lbl_file, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(right), file_row, FALSE, FALSE, 0);

    // Nav row
    GtkWidget* nav_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 6);
    GtkWidget* btn_prev = gtk_button_new_with_label("◀ Prev");
    GtkWidget* btn_next = gtk_button_new_with_label("Next ▶");
    GtkWidget* btn_rand = gtk_button_new_with_label("Random");
    st.entry_jump = gtk_entry_new();
    gtk_entry_set_width_chars(GTK_ENTRY(st.entry_jump), 7);
    GtkWidget* btn_go = gtk_button_new_with_label("Go");
    g_signal_connect(btn_prev, "clicked", G_CALLBACK(on_prev), &st);
    g_signal_connect(btn_next, "clicked", G_CALLBACK(on_next), &st);
    g_signal_connect(btn_rand, "clicked", G_CALLBACK(on_random), &st);
    g_signal_connect(btn_go, "clicked", G_CALLBACK(on_jump), &st);
    g_signal_connect(st.entry_jump, "activate", G_CALLBACK(on_jump), &st);
    gtk_box_pack_start(GTK_BOX(nav_row), btn_prev, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(nav_row), btn_next, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(nav_row), btn_rand, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(nav_row), st.entry_jump, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(nav_row), btn_go, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(right), nav_row, FALSE, FALSE, 0);

    // Filter + index row
    GtkWidget* flt_row = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    st.combo_elo = gtk_combo_box_text_new();
    gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(st.combo_elo), "ALL ELO");
    for (int i = 0; i < 7; ++i) {
        gtk_combo_box_text_append_text(GTK_COMBO_BOX_TEXT(st.combo_elo),
                                       tok::token_name(uint16_t(tok::ELO_BASE + i)).c_str());
    }
    gtk_combo_box_set_active(GTK_COMBO_BOX(st.combo_elo), 0);
    g_signal_connect(st.combo_elo, "changed", G_CALLBACK(on_elo_changed), &st);
    st.lbl_idx = gtk_label_new("0 / 0");
    gtk_style_context_add_class(gtk_widget_get_style_context(st.lbl_idx), "title");
    gtk_box_pack_start(GTK_BOX(flt_row), st.combo_elo, FALSE, FALSE, 0);
    gtk_box_pack_start(GTK_BOX(flt_row), st.lbl_idx, TRUE, TRUE, 0);
    gtk_box_pack_start(GTK_BOX(right), flt_row, FALSE, FALSE, 0);

    auto wrap_card = [&](const char* heading, GtkWidget* body) {
        GtkWidget* box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 4);
        gtk_style_context_add_class(gtk_widget_get_style_context(box), "card");
        GtkWidget* h = gtk_label_new(heading);
        gtk_label_set_xalign(GTK_LABEL(h), 0.0f);
        gtk_style_context_add_class(gtk_widget_get_style_context(h), "title");
        gtk_box_pack_start(GTK_BOX(box), h, FALSE, FALSE, 0);
        gtk_box_pack_start(GTK_BOX(box), body, FALSE, FALSE, 0);
        gtk_box_pack_start(GTK_BOX(right), box, FALSE, FALSE, 0);
    };

    st.lbl_meta = make_mono_label("mono");
    wrap_card("Position & Input Tokens", st.lbl_meta);
    st.lbl_think = make_mono_label("think");
    wrap_card("Structured Output (<thinking> ... <MOVE>)", st.lbl_think);
    st.lbl_stats = make_mono_label("stats");
    wrap_card("Dataset Statistics", st.lbl_stats);

    GtkWidget* legend = gtk_label_new("Legend:  Green arrow = m1   |   Amber arrow = alt cand   |   Red box = THREAT_SQ\nKeys:  ←/→/Space  Prev/Next   |   R  Random   |   Q/Esc  Quit");
    gtk_label_set_xalign(GTK_LABEL(legend), 0.0f);
    gtk_style_context_add_class(gtk_widget_get_style_context(legend), "stats");
    gtk_box_pack_end(GTK_BOX(right), legend, FALSE, FALSE, 0);

    if (!init_path.empty()) open_bld(&st, init_path);
    gtk_widget_show_all(st.window);
    gtk_main();
    return 0;
}
