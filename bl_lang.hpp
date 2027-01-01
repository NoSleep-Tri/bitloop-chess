#pragma once
// bl_lang.hpp — Shared BL-Lang (2,240 tokens), ChessBoard, SIMD I2 Core, and .bld/.bl15 I/O
// Pure C++17, zero external dependencies (STL + <immintrin.h> + <thread>).

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#define BITLOOP_HAS_AVX2 1
#else
#define BITLOOP_HAS_AVX2 0
#endif

#if defined(__AVXVNNI__) && BITLOOP_HAS_AVX2
#define BITLOOP_HAS_AVXVNNI 1
#else
#define BITLOOP_HAS_AVXVNNI 0
#endif

namespace bitloop {

// ============================================================================
// 1. ModelConfig & Fixed BL-Lang Vocabulary (2,240 tokens, multiple of 64)
// ============================================================================
struct ModelConfig {
    int32_t vocab_size     = 2240;
    int32_t d_model        = 768;
    int32_t d_ff           = 2048;
    int32_t n_heads        = 12;
    int32_t n_kv_heads     = 4;
    int32_t window_size    = 1024;
    int32_t prelude_layers = 1;
    int32_t core_layers    = 4;
    int32_t coda_layers    = 1;
    int32_t gqa_every      = 4;     // 4 => 3:1 GLA/GQA, 2 => 1:1 GLA/GQA
    int32_t mtp_heads      = 3;
    int32_t min_loops      = 2;
    int32_t max_loops      = 4;
    float   early_exit_eps = 0.08f;
    float   rms_eps        = 1e-5f;
    float   rope_theta     = 10000.0f;
    int32_t num_threads    = 4;

    int32_t head_dim() const { return d_model / n_heads; }
    bool is_gqa_layer(int32_t core_idx) const {
        return gqa_every > 0 && ((core_idx + 1) % gqa_every == 0);
    }
};

namespace tok {
constexpr int32_t VOCAB_SIZE = 2240;
constexpr int32_t SEQ_LEN    = 96;
constexpr int32_t IN_LEN       = 78; // [0..77]
constexpr int32_t BIDIR_PREFIX = IN_LEN; // Gen-2 Prefix-LM bidirectional GQA on [0..77]
constexpr int32_t OUT_LEN    = 18; // [78..95] (95 is <PAD>)
constexpr int32_t OUT_END    = 95; // exclusive end for CE loss [78..94]
constexpr int32_t T_TGT_IDX    = 78;
constexpr int32_t R_TGT_IDX    = 79;
constexpr int32_t R_PREFILL    = 2;  // Fixed depth for Phase A [0..78] (predicts <T_BIN>, <Rx>)
constexpr int32_t PHASE_SPLIT  = 79; // Phase A: [0..78], Phase B: [79..94]
constexpr int32_t PV_POS       = 86; // position of <PV> (predicts m1 at 87, MTP predicts 88..90)
constexpr int32_t CAND1_TGT_IDX = 83;
constexpr int32_t CAND2_TGT_IDX = 84;
constexpr int32_t M1_PV_TGT     = 87;
constexpr int32_t M2_PV_TGT    = 88;
constexpr int32_t MOVE_TGT_IDX = 93; // token right after <MOVE> (pos 92), 2.0x loss weight

// 0..15 Control
constexpr uint16_t PAD         = 0;
constexpr uint16_t BOS         = 1;
constexpr uint16_t EOS         = 2;
constexpr uint16_t LAST4       = 3;
constexpr uint16_t THINK       = 4;
constexpr uint16_t PV          = 5;
constexpr uint16_t UNK         = 6;
constexpr uint16_t THINK_OPEN  = 7;  // <thinking>
constexpr uint16_t THINK_CLOSE = 8;  // </thinking>
constexpr uint16_t CAND        = 9;  // <CAND>
constexpr uint16_t MOVE_TOK    = 10; // <MOVE>

// 16..127 Board state & rules + threat targets
constexpr uint16_t PIECE_BASE = 16; // 16=EMPTY, 17..22=WP..WK, 23..28=BP..BK
constexpr uint16_t W_TURN     = 29;
constexpr uint16_t B_TURN     = 30;
constexpr uint16_t CK_1       = 31;
constexpr uint16_t CK_0       = 32;
constexpr uint16_t CQ_1       = 33;
constexpr uint16_t CQ_0       = 34;
constexpr uint16_t ck_1       = 35;
constexpr uint16_t ck_0       = 36;
constexpr uint16_t cq_1       = 37;
constexpr uint16_t cq_0       = 38;
constexpr uint16_t EP_BASE    = 39; // 39..46 = EP_A..EP_H
constexpr uint16_t NO_EP      = 47;
constexpr uint16_t THREAT_BASE = 48; // 48..111 = @a1..@h8
constexpr uint16_t THREAT_NONE = 112;
// Gen-5 working memory registers & repetition tokens (113..123, keeping 124..127 spare)
constexpr uint16_t MEM_BASE    = 113; // 113..120: <MEM_0> .. <MEM_7>
constexpr uint16_t MEM_COUNT   = 8;
constexpr uint16_t REP_BASE    = 121; // 121..123: <P0>, <P1>, <P2>

// 128..207 Elo, Clock, Think time, Loops, Eval, Tag
constexpr uint16_t ELO_BASE  = 128; // 128..134: E600, E900, E1200, E1500, E1800, E2100, E2500+
constexpr uint16_t ELO_COUNT = 7;
constexpr uint16_t CLK_OK    = 135;
constexpr uint16_t CLK_MID   = 136;
constexpr uint16_t CLK_LOW   = 137; // <30s
constexpr uint16_t CLK_PANIC = 138; // <10s
constexpr uint16_t T_BASE    = 139; // 139..143: INST, FAST, MED, LONG, DEEP
constexpr uint16_t T_INST    = 139;
constexpr uint16_t T_FAST    = 140;
constexpr uint16_t T_MED     = 141;
constexpr uint16_t T_LONG    = 142;
constexpr uint16_t T_DEEP    = 143;
constexpr uint16_t R_BASE    = 144; // 144..148: R1, R2, R3, R4, R6
constexpr uint16_t R1        = 144;
constexpr uint16_t R2        = 145;
constexpr uint16_t R3        = 146;
constexpr uint16_t R4        = 147;
constexpr uint16_t R6        = 148;
constexpr uint16_t EV_BASE   = 149; // 149..159: EV_-5 .. EV_+5
constexpr uint16_t TAG_QUIET   = 160;
constexpr uint16_t TAG_CAPTURE = 161;
constexpr uint16_t TAG_CHECK   = 162;
constexpr uint16_t TAG_PROMO   = 163;
constexpr uint16_t TAG_ENDGAME = 164;

// Gen-3 deterministic tactical reasoning tokens (165..188, keeping 189..207 spare)
constexpr uint16_t POS_BASE      = 165; // 165..175: <POS_-5> .. <POS_+5>
constexpr uint16_t TAC_BASE      = 176; // 176..181: <TAC_NONE>..<TAC_CHECK>
constexpr uint16_t TAC_NONE      = 176;
constexpr uint16_t TAC_HANG      = 177;
constexpr uint16_t TAC_PIN       = 178;
constexpr uint16_t TAC_SKEWER    = 179;
constexpr uint16_t TAC_FORK      = 180;
constexpr uint16_t TAC_CHECK     = 181;
constexpr uint16_t TRD_BASE      = 182; // 182..188: <TRD_QUIET>..<TRD_DEFEND>
constexpr uint16_t TRD_QUIET     = 182;
constexpr uint16_t TRD_TAKE_FREE = 183;
constexpr uint16_t TRD_GOOD      = 184;
constexpr uint16_t TRD_EQ        = 185;
constexpr uint16_t TRD_BAD       = 186;
constexpr uint16_t TRD_EVADE     = 187;
constexpr uint16_t TRD_DEFEND    = 188;

// Gen-5 1-token symbolic continuous reasoning tags (189..197, keeping 198..207 spare)
constexpr uint16_t SYM_D  = 189; // <D> draft move
constexpr uint16_t SYM_R  = 190; // <R> refute move
constexpr uint16_t SYM_C0 = 191; // <C0> OK
constexpr uint16_t SYM_C1 = 192; // <C1> SEE <= -2
constexpr uint16_t SYM_C2 = 193; // <C2> tactical trap
constexpr uint16_t SYM_C3 = 194; // <C3> repetition while ahead
constexpr uint16_t SYM_L  = 195; // <L> loop again
constexpr uint16_t SYM_H  = 196; // <H> halt
constexpr uint16_t SYM_M  = 197; // <M> final move

// Gen-5 fixed sequence layout (112 tokens, BLD4 / BL19):
// IN  [0..94]: <MEM_0..7> [0..7], 64 squares [8..71], turn [72], castle [73..76], ep [77],
//              elo [78], clk [79], rep [80], last12 [81..92], <LAST4> [93], <thinking> [94]
// Refute [95..109]: <D> bad <R> r_w <C1..3> <L> <D> m* <R> r_b <C0> <H> <M> m* <EOS>
// Direct [95..103]: <D> m*  <R> r_b <C0>    <H> <M> m* <EOS>
constexpr int32_t SEQ_LEN_V5      = 112;
constexpr int32_t IN_LEN_V5       = 95;
constexpr int32_t OUT_START_V5    = 95;
constexpr int32_t OUT_LEN_V5      = 17;
constexpr int32_t OUT_END_V5      = 110;
constexpr int32_t BIDIR_PREFIX_V5 = 95;
constexpr int32_t PHASE_SPLIT_V5  = 95;
constexpr int32_t R_PREFILL_V5    = 2;
constexpr int32_t BOARD_OFF_V5    = 8;
constexpr int32_t TURN_IDX_V5     = 72;
constexpr int32_t CASTLE_IDX_V5   = 73;
constexpr int32_t EP_IDX_V5       = 77;
constexpr int32_t ELO_IDX_V5      = 78;
constexpr int32_t CLK_IDX_V5      = 79;
constexpr int32_t REP_IDX_V5      = 80;
constexpr int32_t LAST12_OFF_V5   = 81;
constexpr int32_t LAST12_LEN_V5   = 12;
constexpr int32_t D1_POS_V5       = 95;
constexpr int32_t D1_TGT_V5       = 96;
constexpr int32_t R1_POS_V5       = 97;
constexpr int32_t R1_TGT_V5       = 98;
constexpr int32_t C1_TGT_V5       = 99;
constexpr int32_t H1_TGT_V5       = 100;
constexpr int32_t D2_TGT_V5       = 102;
constexpr int32_t R2_TGT_V5       = 104;
constexpr int32_t C2_TGT_V5       = 105;
constexpr int32_t H2_TGT_V5       = 106;
constexpr int32_t MOVE_DIRECT_V5  = 102;
constexpr int32_t MOVE_REFUTE_V5  = 108;

// Gen-3 fixed sequence layout (100 tokens, BLD3 / BL18):
// IN  [0..77]: unchanged (BIDIR_PREFIX=78, PHASE_SPLIT=79, R_PREFILL=2)
// OUT [78..97]: T, R, TAG, POS_EVAL, THREAT_TYPE, THREAT_SQ, TRADE,
//               <CAND>, c1, c2, <EVAL>, <PV>, m1..m4, </thinking>, <MOVE>, m1, <EOS>
// [98..99]: <PAD>
constexpr int32_t SEQ_LEN_V3      = 100;
constexpr int32_t OUT_LEN_V3      = 22;
constexpr int32_t OUT_END_V3      = 98;
constexpr int32_t T_TGT_IDX_V3    = 78;
constexpr int32_t R_TGT_IDX_V3    = 79;
constexpr int32_t TAG_TGT_IDX_V3  = 80;
constexpr int32_t POS_EVAL_IDX_V3 = 81;
constexpr int32_t TAC_TYPE_IDX_V3 = 82;
constexpr int32_t THREAT_SQ_IDX_V3= 83;
constexpr int32_t TRADE_IDX_V3    = 84;
constexpr int32_t CAND_POS_V3     = 85;
constexpr int32_t CAND1_V3        = 86;
constexpr int32_t CAND2_V3        = 87;
constexpr int32_t EVAL_V3         = 88;
constexpr int32_t PV_POS_V3       = 89;
constexpr int32_t M1_PV_V3        = 90;
constexpr int32_t M2_PV_V3        = 91;
constexpr int32_t THINK_CLOSE_V3  = 94;
constexpr int32_t MOVE_POS_V3     = 95;
constexpr int32_t MOVE_TGT_V3     = 96;
constexpr int32_t EOS_V3          = 97;

// 208..2175 Action Space (1,968 geometric UCI moves)
constexpr uint16_t MOVE_BASE  = 208;
constexpr uint16_t MOVE_COUNT = 1968;

inline uint16_t elo_to_tok(int elo) {
    if (elo < 750)  return ELO_BASE + 0; // <E600>
    if (elo < 1050) return ELO_BASE + 1; // <E900>
    if (elo < 1350) return ELO_BASE + 2; // <E1200>
    if (elo < 1650) return ELO_BASE + 3; // <E1500>
    if (elo < 1950) return ELO_BASE + 4; // <E1800>
    if (elo < 2300) return ELO_BASE + 5; // <E2100>
    return ELO_BASE + 6;                 // <E2500+>
}

inline uint16_t clk_to_tok(double sec, double base_sec) {
    if (sec < 10.0) return CLK_PANIC;
    if (sec < 30.0) return CLK_LOW;
    if (base_sec > 0.0 && sec < 0.35 * base_sec) return CLK_MID;
    return CLK_OK;
}

inline uint16_t think_ratio_to_tok(double ratio) {
    if (ratio < 0.01) return T_INST;
    if (ratio < 0.03) return T_FAST;
    if (ratio < 0.08) return T_MED;
    if (ratio < 0.15) return T_LONG;
    return T_DEEP;
}

inline uint16_t t_tok_to_r_tok(uint16_t t_tok) {
    int idx = std::max(0, std::min(4, int(t_tok) - int(T_BASE)));
    return static_cast<uint16_t>(R_BASE + idx);
}

inline int32_t r_tok_to_loops(uint16_t r_tok) {
    static constexpr int32_t kLoops[5] = {1, 2, 3, 4, 6};
    int idx = std::max(0, std::min(4, int(r_tok) - int(R_BASE)));
    return kLoops[idx];
}

inline uint16_t eval_to_tok(int mat_diff) {
    int c = std::max(-5, std::min(5, mat_diff));
    return static_cast<uint16_t>(EV_BASE + c + 5);
}

inline uint16_t pos_cp_to_tok(int cp) {
    int rounded = (cp >= 0 ? (cp + 50) : (cp - 50)) / 100;
    int c = std::max(-5, std::min(5, rounded));
    return static_cast<uint16_t>(POS_BASE + c + 5);
}

struct MoveVocab {
    std::vector<std::string> id_to_uci;
    std::unordered_map<std::string, uint16_t> uci_to_id;

    MoveVocab() {
        id_to_uci.reserve(MOVE_COUNT);
        auto sq_str = [](int sq) {
            std::string s(2, 'a');
            s[0] = char('a' + (sq & 7));
            s[1] = char('1' + (sq >> 3));
            return s;
        };
        auto add = [&](const std::string& uci) {
            uint16_t id = static_cast<uint16_t>(MOVE_BASE + id_to_uci.size());
            uci_to_id[uci] = id;
            id_to_uci.push_back(uci);
        };

        static constexpr int qdr[8] = {1, -1, 0, 0, 1, 1, -1, -1};
        static constexpr int qdc[8] = {0, 0, 1, -1, 1, -1, 1, -1};
        static constexpr int ndr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
        static constexpr int ndc[8] = {1, -1, 2, -2, 2, -2, 1, -1};
        static constexpr char promos[4] = {'q', 'r', 'b', 'n'};

        // 1,456 queen-ray moves
        for (int s = 0; s < 64; ++s) {
            int r = s >> 3, c = s & 7;
            for (int d = 0; d < 8; ++d) {
                for (int step = 1; step < 8; ++step) {
                    int nr = r + qdr[d] * step, nc = c + qdc[d] * step;
                    if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                    add(sq_str(s) + sq_str(nr * 8 + nc));
                }
            }
        }
        // 336 knight moves
        for (int s = 0; s < 64; ++s) {
            int r = s >> 3, c = s & 7;
            for (int d = 0; d < 8; ++d) {
                int nr = r + ndr[d], nc = c + ndc[d];
                if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) {
                    add(sq_str(s) + sq_str(nr * 8 + nc));
                }
            }
        }
        // 176 promotions (44 pairs x 4 pieces)
        for (int c = 0; c < 8; ++c) {
            for (int dc = -1; dc <= 1; ++dc) {
                int nc = c + dc;
                if (nc < 0 || nc > 7) continue;
                for (char p : promos) add(sq_str(6 * 8 + c) + sq_str(7 * 8 + nc) + p);
                for (char p : promos) add(sq_str(1 * 8 + c) + sq_str(0 * 8 + nc) + p);
            }
        }
    }

    uint16_t encode(const std::string& uci) const {
        auto it = uci_to_id.find(uci);
        return (it != uci_to_id.end()) ? it->second : UNK;
    }

    const std::string& decode(uint16_t id) const {
        static const std::string kEmpty;
        if (id < MOVE_BASE || id >= MOVE_BASE + id_to_uci.size()) return kEmpty;
        return id_to_uci[id - MOVE_BASE];
    }
};

inline const MoveVocab& move_vocab() {
    static const MoveVocab v;
    return v;
}

inline std::string token_name(uint16_t id) {
    if (id == PAD) return "<PAD>";
    if (id == BOS) return "<BOS>";
    if (id == EOS) return "<EOS>";
    if (id == LAST4) return "<LAST4>";
    if (id == THINK) return "<THINK>";
    if (id == PV) return "<PV>";
    if (id == UNK) return "<UNK>";
    if (id == THINK_OPEN) return "<thinking>";
    if (id == THINK_CLOSE) return "</thinking>";
    if (id == CAND) return "<CAND>";
    if (id == MOVE_TOK) return "<MOVE>";
    static const char* kPieces[13] = {"EMPTY","WP","WN","WB","WR","WQ","WK","BP","BN","BB","BR","BQ","BK"};
    if (id >= PIECE_BASE && id < PIECE_BASE + 13) return kPieces[id - PIECE_BASE];
    if (id == W_TURN) return "W_TURN";
    if (id == B_TURN) return "B_TURN";
    static const char* kCastle[8] = {"CK_1","CK_0","CQ_1","CQ_0","ck_1","ck_0","cq_1","cq_0"};
    if (id >= CK_1 && id <= cq_0) return kCastle[id - CK_1];
    if (id >= EP_BASE && id < NO_EP) return std::string("EP_") + char('A' + (id - EP_BASE));
    if (id == NO_EP) return "NO_EP";
    if (id >= THREAT_BASE && id < THREAT_NONE) {
        int sq = int(id) - int(THREAT_BASE);
        return std::string("@") + char('a' + (sq & 7)) + char('1' + (sq >> 3));
    }
    if (id == THREAT_NONE) return "THREAT_NONE";
    if (id >= MEM_BASE && id < MEM_BASE + MEM_COUNT) return "<MEM_" + std::to_string(id - MEM_BASE) + ">";
    if (id >= REP_BASE && id < REP_BASE + 3) return "<P" + std::to_string(id - REP_BASE) + ">";
    static const char* kElo[7] = {"<E600>","<E900>","<E1200>","<E1500>","<E1800>","<E2100>","<E2500+>"};
    if (id >= ELO_BASE && id < ELO_BASE + 7) return kElo[id - ELO_BASE];
    static const char* kClk[4] = {"<CLK_OK>","<CLK_MID>","<CLK_LOW>","<CLK_PANIC>"};
    if (id >= CLK_OK && id <= CLK_PANIC) return kClk[id - CLK_OK];
    static const char* kT[5] = {"<T_INST>","<T_FAST>","<T_MED>","<T_LONG>","<T_DEEP>"};
    if (id >= T_BASE && id <= T_DEEP) return kT[id - T_BASE];
    static const char* kR[5] = {"<R1>","<R2>","<R3>","<R4>","<R6>"};
    if (id >= R_BASE && id <= R6) return kR[id - R_BASE];
    if (id >= EV_BASE && id < EV_BASE + 11) {
        int ev = int(id) - int(EV_BASE) - 5;
        return "EV_" + (ev >= 0 ? std::string("+") : std::string()) + std::to_string(ev);
    }
    static const char* kTags[5] = {"QUIET","CAPTURE","CHECK","PROMO","ENDGAME"};
    if (id >= TAG_QUIET && id <= TAG_ENDGAME) return kTags[id - TAG_QUIET];
    if (id >= POS_BASE && id < POS_BASE + 11) {
        int pv = int(id) - int(POS_BASE) - 5;
        return "POS_" + (pv >= 0 ? std::string("+") : std::string()) + std::to_string(pv);
    }
    static const char* kTac[6] = {"TAC_NONE","TAC_HANG","TAC_PIN","TAC_SKEWER","TAC_FORK","TAC_CHECK"};
    if (id >= TAC_BASE && id < TAC_BASE + 6) return kTac[id - TAC_BASE];
    static const char* kTrd[7] = {"TRD_QUIET","TRD_TAKE_FREE","TRD_GOOD","TRD_EQ","TRD_BAD","TRD_EVADE","TRD_DEFEND"};
    if (id >= TRD_BASE && id < TRD_BASE + 7) return kTrd[id - TRD_BASE];
    static const char* kSym[9] = {"<D>","<R>","<C0>","<C1>","<C2>","<C3>","<L>","<H>","<M>"};
    if (id >= SYM_D && id <= SYM_M) return kSym[id - SYM_D];
    if (id >= MOVE_BASE && id < MOVE_BASE + MOVE_COUNT) return move_vocab().decode(id);
    return "<RSV>";
}

} // namespace tok

// ============================================================================
// 2. Zero-Dependency ChessBoard (Legal Move Gen, Perft, SAN->UCI, Eval, Encode)
// ============================================================================
enum Piece : uint8_t {
    P_EMPTY = 0,
    P_WP = 1, P_WN = 2, P_WB = 3, P_WR = 4, P_WQ = 5, P_WK = 6,
    P_BP = 7, P_BN = 8, P_BB = 9, P_BR = 10, P_BQ = 11, P_BK = 12
};

struct Move {
    uint8_t from = 0;
    uint8_t to = 0;
    uint8_t promo = 0; // 0, 2=N, 3=B, 4=R, 5=Q (colorless type 1..6)
    uint8_t flags = 0; // bit0=capture, bit1=ep, bit2=castle

    std::string to_uci() const {
        std::string s(4, 'a');
        s[0] = char('a' + (from & 7));
        s[1] = char('1' + (from >> 3));
        s[2] = char('a' + (to & 7));
        s[3] = char('1' + (to >> 3));
        if (promo) {
            static constexpr char kP[6] = {0, 0, 'n', 'b', 'r', 'q'};
            s.push_back(kP[promo]);
        }
        return s;
    }
};

struct ChessBoard {
    uint8_t sq[64] = {};
    bool white_to_move = true;
    uint8_t castling = 0x0F; // bit0=WK, bit1=WQ, bit2=BK, bit3=BQ
    int8_t ep_sq = -1;
    int32_t halfmove = 0;
    int32_t fullmove = 1;

    static inline bool is_white(uint8_t p) { return p >= P_WP && p <= P_WK; }
    static inline bool is_black(uint8_t p) { return p >= P_BP && p <= P_BK; }
    static inline bool is_color(uint8_t p, bool w) { return w ? is_white(p) : is_black(p); }
    static inline uint8_t ptype(uint8_t p) {
        if (p == 0) return 0;
        return (p <= P_WK) ? p : uint8_t(p - 6); // 1=P,2=N,3=B,4=R,5=Q,6=K
    }

    void reset_startpos() {
        load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    }

    static ChessBoard startpos() {
        ChessBoard b;
        b.reset_startpos();
        return b;
    }

    bool load_fen(const std::string& fen) {
        std::memset(sq, 0, sizeof(sq));
        white_to_move = true;
        castling = 0;
        ep_sq = -1;
        halfmove = 0;
        fullmove = 1;
        std::istringstream iss(fen);
        std::string board_s, turn_s, cas_s, ep_s;
        if (!(iss >> board_s >> turn_s >> cas_s >> ep_s)) return false;
        int r = 7, c = 0;
        for (char ch : board_s) {
            if (ch == '/') {
                if (c != 8 || r == 0) return false;
                --r;
                c = 0;
                continue;
            }
            if (ch >= '1' && ch <= '8') {
                c += ch - '0';
                if (c > 8) return false;
                continue;
            }
            if (r < 0 || r > 7 || c < 0 || c > 7) return false;
            uint8_t p = 0;
            switch (ch) {
                case 'P': p = P_WP; break; case 'N': p = P_WN; break; case 'B': p = P_WB; break;
                case 'R': p = P_WR; break; case 'Q': p = P_WQ; break; case 'K': p = P_WK; break;
                case 'p': p = P_BP; break; case 'n': p = P_BN; break; case 'b': p = P_BB; break;
                case 'r': p = P_BR; break; case 'q': p = P_BQ; break; case 'k': p = P_BK; break;
                default: return false;
            }
            sq[r * 8 + c] = p;
            ++c;
        }
        if (r != 0 || c != 8) return false;
        if (turn_s == "w") white_to_move = true;
        else if (turn_s == "b") white_to_move = false;
        else return false;
        if (cas_s != "-") {
            for (char ch : cas_s) {
                if (ch == 'K') castling |= 1;
                else if (ch == 'Q') castling |= 2;
                else if (ch == 'k') castling |= 4;
                else if (ch == 'q') castling |= 8;
                else return false;
            }
        }
        if (ep_s != "-") {
            if (ep_s.size() != 2 || ep_s[0] < 'a' || ep_s[0] > 'h' || ep_s[1] < '1' || ep_s[1] > '8') return false;
            ep_sq = int8_t((ep_s[1] - '1') * 8 + (ep_s[0] - 'a'));
        }
        int32_t hm = 0, fm = 1;
        if (iss >> hm) halfmove = std::max(int32_t(0), hm);
        if (iss >> fm) fullmove = std::max(int32_t(1), fm);
        return true;
    }

    bool set_fen(const std::string& fen) { return load_fen(fen); }

    int find_king(bool white) const {
        uint8_t k = white ? P_WK : P_BK;
        for (int i = 0; i < 64; ++i) if (sq[i] == k) return i;
        return -1;
    }

    bool is_attacked(int s, bool by_white) const {
        int r = s >> 3, c = s & 7;
        // Pawns
        int pr = by_white ? (r - 1) : (r + 1);
        uint8_t pawn = by_white ? P_WP : P_BP;
        if (pr >= 0 && pr < 8) {
            if (c > 0 && sq[pr * 8 + c - 1] == pawn) return true;
            if (c < 7 && sq[pr * 8 + c + 1] == pawn) return true;
        }
        // Knights
        static constexpr int ndr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
        static constexpr int ndc[8] = {1, -1, 2, -2, 2, -2, 1, -1};
        uint8_t knight = by_white ? P_WN : P_BN;
        for (int d = 0; d < 8; ++d) {
            int nr = r + ndr[d], nc = c + ndc[d];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && sq[nr * 8 + nc] == knight) return true;
        }
        // King
        uint8_t king = by_white ? P_WK : P_BK;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int nr = r + dr, nc = c + dc;
                if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && sq[nr * 8 + nc] == king) return true;
            }
        }
        // Sliders
        static constexpr int odr[4] = {1, -1, 0, 0};
        static constexpr int odc[4] = {0, 0, 1, -1};
        uint8_t rook = by_white ? P_WR : P_BR, queen = by_white ? P_WQ : P_BQ;
        for (int d = 0; d < 4; ++d) {
            for (int step = 1; step < 8; ++step) {
                int nr = r + odr[d] * step, nc = c + odc[d] * step;
                if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                uint8_t p = sq[nr * 8 + nc];
                if (p) { if (p == rook || p == queen) return true; break; }
            }
        }
        static constexpr int ddr[4] = {1, 1, -1, -1};
        static constexpr int ddc[4] = {1, -1, 1, -1};
        uint8_t bishop = by_white ? P_WB : P_BB;
        for (int d = 0; d < 4; ++d) {
            for (int step = 1; step < 8; ++step) {
                int nr = r + ddr[d] * step, nc = c + ddc[d] * step;
                if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                uint8_t p = sq[nr * 8 + nc];
                if (p) { if (p == bishop || p == queen) return true; break; }
            }
        }
        return false;
    }

    bool in_check(bool white) const {
        int ks = find_king(white);
        return ks >= 0 && is_attacked(ks, !white);
    }

    void make_move(const Move& m) {
        uint8_t p = sq[m.from];
        uint8_t pt = ptype(p);
        bool w = white_to_move;

        sq[m.from] = P_EMPTY;
        if (m.flags & 2) {
            int cap_sq = w ? (m.to - 8) : (m.to + 8);
            sq[cap_sq] = P_EMPTY;
        }
        if (m.flags & 4) {
            if (m.to == 6)  { sq[7] = P_EMPTY; sq[5] = P_WR; }
            if (m.to == 2)  { sq[0] = P_EMPTY; sq[3] = P_WR; }
            if (m.to == 62) { sq[63] = P_EMPTY; sq[61] = P_BR; }
            if (m.to == 58) { sq[56] = P_EMPTY; sq[59] = P_BR; }
        }
        sq[m.to] = m.promo ? uint8_t(m.promo + (w ? 0 : 6)) : p;

        // Update castling rights
        if (m.from == 4 || m.to == 4)   castling &= uint8_t(~3);
        if (m.from == 60 || m.to == 60) castling &= uint8_t(~12);
        if (m.from == 7 || m.to == 7)   castling &= uint8_t(~1);
        if (m.from == 0 || m.to == 0)   castling &= uint8_t(~2);
        if (m.from == 63 || m.to == 63) castling &= uint8_t(~4);
        if (m.from == 56 || m.to == 56) castling &= uint8_t(~8);

        // En-passant square & clocks
        if (pt == 1 || (m.flags & 1)) halfmove = 0;
        else ++halfmove;
        if (!w) ++fullmove;
        ep_sq = -1;
        if (pt == 1 && std::abs(int(m.to) - int(m.from)) == 16) {
            ep_sq = int8_t((int(m.from) + int(m.to)) / 2);
        }
        white_to_move = !white_to_move;
    }

    std::vector<Move> generate_legal() const {
        std::vector<Move> pseudo;
        pseudo.reserve(64);
        bool w = white_to_move;
        auto push_pawn = [&](int from, int to, uint8_t flags) {
            int tr = to >> 3;
            if ((w && tr == 7) || (!w && tr == 0)) {
                for (uint8_t pr : {uint8_t(5), uint8_t(4), uint8_t(3), uint8_t(2)}) {
                    pseudo.push_back({uint8_t(from), uint8_t(to), pr, flags});
                }
            } else {
                pseudo.push_back({uint8_t(from), uint8_t(to), 0, flags});
            }
        };

        for (int s = 0; s < 64; ++s) {
            uint8_t p = sq[s];
            if (!is_color(p, w)) continue;
            uint8_t pt = ptype(p);
            int r = s >> 3, c = s & 7;
            if (pt == 1) {
                int dir = w ? 1 : -1;
                int start_r = w ? 1 : 6;
                int nr = r + dir;
                if (nr >= 0 && nr < 8) {
                    int fwd = nr * 8 + c;
                    if (!sq[fwd]) {
                        push_pawn(s, fwd, 0);
                        int nr2 = r + 2 * dir;
                        if (r == start_r && !sq[nr2 * 8 + c]) {
                            pseudo.push_back({uint8_t(s), uint8_t(nr2 * 8 + c), 0, 0});
                        }
                    }
                    for (int dc : {-1, 1}) {
                        int nc = c + dc;
                        if (nc < 0 || nc > 7) continue;
                        int cap = nr * 8 + nc;
                        if (is_color(sq[cap], !w)) push_pawn(s, cap, 1);
                        else if (cap == ep_sq) push_pawn(s, cap, 3);
                    }
                }
            } else if (pt == 2) {
                static constexpr int ndr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
                static constexpr int ndc[8] = {1, -1, 2, -2, 2, -2, 1, -1};
                for (int d = 0; d < 8; ++d) {
                    int nr = r + ndr[d], nc = c + ndc[d];
                    if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
                    int to = nr * 8 + nc;
                    if (!is_color(sq[to], w)) pseudo.push_back({uint8_t(s), uint8_t(to), 0, sq[to] ? uint8_t(1) : uint8_t(0)});
                }
            } else if (pt == 3 || pt == 4 || pt == 5) {
                static constexpr int dr[8] = {1, -1, 0, 0, 1, 1, -1, -1};
                static constexpr int dc[8] = {0, 0, 1, -1, 1, -1, 1, -1};
                int d0 = (pt == 3) ? 4 : 0;
                int d1 = (pt == 4) ? 4 : 8;
                for (int d = d0; d < d1; ++d) {
                    for (int step = 1; step < 8; ++step) {
                        int nr = r + dr[d] * step, nc = c + dc[d] * step;
                        if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                        int to = nr * 8 + nc;
                        if (is_color(sq[to], w)) break;
                        pseudo.push_back({uint8_t(s), uint8_t(to), 0, sq[to] ? uint8_t(1) : uint8_t(0)});
                        if (sq[to]) break;
                    }
                }
            } else if (pt == 6) {
                for (int dr = -1; dr <= 1; ++dr) {
                    for (int dc = -1; dc <= 1; ++dc) {
                        if (dr == 0 && dc == 0) continue;
                        int nr = r + dr, nc = c + dc;
                        if (nr < 0 || nr > 7 || nc < 0 || nc > 7) continue;
                        int to = nr * 8 + nc;
                        if (!is_color(sq[to], w)) pseudo.push_back({uint8_t(s), uint8_t(to), 0, sq[to] ? uint8_t(1) : uint8_t(0)});
                    }
                }
                if (w && s == 4 && !in_check(true)) {
                    if ((castling & 1) && sq[7] == P_WR && !sq[5] && !sq[6] && !is_attacked(5, false) && !is_attacked(6, false))
                        pseudo.push_back({4, 6, 0, 4});
                    if ((castling & 2) && sq[0] == P_WR && !sq[1] && !sq[2] && !sq[3] && !is_attacked(3, false) && !is_attacked(2, false))
                        pseudo.push_back({4, 2, 0, 4});
                } else if (!w && s == 60 && !in_check(false)) {
                    if ((castling & 4) && sq[63] == P_BR && !sq[61] && !sq[62] && !is_attacked(61, true) && !is_attacked(62, true))
                        pseudo.push_back({60, 62, 0, 4});
                    if ((castling & 8) && sq[56] == P_BR && !sq[57] && !sq[58] && !sq[59] && !is_attacked(59, true) && !is_attacked(58, true))
                        pseudo.push_back({60, 58, 0, 4});
                }
            }
        }

        std::vector<Move> legal;
        legal.reserve(pseudo.size());
        for (const auto& m : pseudo) {
            ChessBoard copy = *this;
            copy.make_move(m);
            if (!copy.in_check(w)) legal.push_back(m);
        }
        return legal;
    }

    uint64_t perft(int depth) const {
        if (depth == 0) return 1;
        auto moves = generate_legal();
        if (depth == 1) return moves.size();
        uint64_t nodes = 0;
        for (const auto& m : moves) {
            ChessBoard copy = *this;
            copy.make_move(m);
            nodes += copy.perft(depth - 1);
        }
        return nodes;
    }

    bool find_uci_move(const std::string& uci, Move& out) const {
        for (const auto& m : generate_legal()) {
            if (m.to_uci() == uci) { out = m; return true; }
        }
        return false;
    }

    bool san_to_move(std::string san, Move& out) const {
        while (!san.empty() && (san.back() == '+' || san.back() == '#' || san.back() == '!' || san.back() == '?')) {
            san.pop_back();
        }
        if (san.empty()) return false;
        auto legal = generate_legal();
        if (san == "O-O" || san == "0-0") {
            uint8_t kf = white_to_move ? 4 : 60, kt = white_to_move ? 6 : 62;
            for (const auto& m : legal) if (m.from == kf && m.to == kt && (m.flags & 4)) { out = m; return true; }
            return false;
        }
        if (san == "O-O-O" || san == "0-0-0") {
            uint8_t kf = white_to_move ? 4 : 60, kt = white_to_move ? 2 : 58;
            for (const auto& m : legal) if (m.from == kf && m.to == kt && (m.flags & 4)) { out = m; return true; }
            return false;
        }
        uint8_t promo = 0;
        auto eq_pos = san.find('=');
        if (eq_pos != std::string::npos && eq_pos + 1 < san.size()) {
            char pc = char(std::toupper(static_cast<unsigned char>(san[eq_pos + 1])));
            if (pc == 'Q') promo = 5;
            else if (pc == 'R') promo = 4;
            else if (pc == 'B') promo = 3;
            else if (pc == 'N') promo = 2;
            san = san.substr(0, eq_pos);
        }
        // Strip 'x' capture markers
        std::string s;
        for (char ch : san) if (ch != 'x') s.push_back(ch);
        if (s.size() < 2) return false;
        int to_file = s[s.size() - 2] - 'a';
        int to_rank = s[s.size() - 1] - '1';
        if (to_file < 0 || to_file > 7 || to_rank < 0 || to_rank > 7) return false;
        uint8_t to_sq = uint8_t(to_rank * 8 + to_file);
        s.resize(s.size() - 2);

        uint8_t want_pt = 1;
        if (!s.empty() && s[0] >= 'A' && s[0] <= 'Z') {
            switch (s[0]) {
                case 'N': want_pt = 2; break;
                case 'B': want_pt = 3; break;
                case 'R': want_pt = 4; break;
                case 'Q': want_pt = 5; break;
                case 'K': want_pt = 6; break;
                default: return false;
            }
            s.erase(s.begin());
        }
        int dis_file = -1, dis_rank = -1;
        for (char ch : s) {
            if (ch >= 'a' && ch <= 'h') dis_file = ch - 'a';
            else if (ch >= '1' && ch <= '8') dis_rank = ch - '1';
        }
        for (const auto& m : legal) {
            if (m.to != to_sq) continue;
            if (ptype(sq[m.from]) != want_pt) continue;
            if (m.promo != promo) continue;
            if (dis_file >= 0 && (m.from & 7) != dis_file) continue;
            if (dis_rank >= 0 && (m.from >> 3) != dis_rank) continue;
            out = m;
            return true;
        }
        return false;
    }

    int material_diff_stm() const {
        static constexpr int kVal[7] = {0, 1, 3, 3, 5, 9, 0};
        int score = 0;
        for (int i = 0; i < 64; ++i) {
            uint8_t p = sq[i];
            if (!p) continue;
            int v = kVal[ptype(p)];
            score += is_white(p) ? v : -v;
        }
        return white_to_move ? score : -score;
    }

    bool is_endgame() const {
        int non_pawn = 0;
        bool wq = false, bq = false;
        for (int i = 0; i < 64; ++i) {
            uint8_t p = sq[i];
            uint8_t pt = ptype(p);
            if (pt == 5) { if (is_white(p)) wq = true; else bq = true; non_pawn += 9; }
            else if (pt == 4) non_pawn += 5;
            else if (pt == 2 || pt == 3) non_pawn += 3;
        }
        return (!wq && !bq) || non_pawn <= 18;
    }

    uint16_t classify_move_tag(const Move& m) const {
        if (m.promo) return tok::TAG_PROMO;
        ChessBoard after = *this;
        after.make_move(m);
        if (after.in_check(after.white_to_move)) return tok::TAG_CHECK;
        if (m.flags & 1) return tok::TAG_CAPTURE;
        if (is_endgame()) return tok::TAG_ENDGAME;
        return tok::TAG_QUIET;
    }

    uint16_t find_threat_sq() const {
        static constexpr int kVal[7] = {0, 1, 3, 3, 5, 9, 100};
        int best_sq = -1, best_val = 0;
        for (int s = 0; s < 64; ++s) {
            uint8_t p = sq[s];
            if (!is_color(p, white_to_move)) continue;
            int v = kVal[ptype(p)];
            if (v > best_val && is_attacked(s, !white_to_move)) {
                best_val = v;
                best_sq = s;
            }
        }
        return (best_sq >= 0) ? static_cast<uint16_t>(tok::THREAT_BASE + best_sq) : tok::THREAT_NONE;
    }

    static inline int piece_val_pawns(uint8_t p) {
        static constexpr int kVal[7] = {0, 1, 3, 3, 5, 9, 100};
        return kVal[ptype(p)];
    }

    static inline int piece_val_cp(uint8_t p) {
        static constexpr int kVal[7] = {0, 100, 320, 330, 500, 900, 0};
        return kVal[ptype(p)];
    }

    inline int mvv_lva_score(const Move& m) const {
        int victim = (m.flags & 2) ? 1 : piece_val_pawns(sq[m.to]);
        int promo_gain = m.promo ? (piece_val_pawns(m.promo) - 1) : 0;
        int attacker = piece_val_pawns(sq[m.from]);
        return 10 * (victim + promo_gain) - attacker;
    }

    int min_attacker_val(int s, bool by_white) const {
        int best = 999;
        int r = s >> 3, c = s & 7;
        int pr = by_white ? (r - 1) : (r + 1);
        uint8_t pawn = by_white ? P_WP : P_BP;
        if (pr >= 0 && pr < 8) {
            if ((c > 0 && sq[pr * 8 + c - 1] == pawn) || (c < 7 && sq[pr * 8 + c + 1] == pawn)) return 1;
        }
        static constexpr int ndr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
        static constexpr int ndc[8] = {1, -1, 2, -2, 2, -2, 1, -1};
        uint8_t knight = by_white ? P_WN : P_BN;
        for (int d = 0; d < 8; ++d) {
            int nr = r + ndr[d], nc = c + ndc[d];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && sq[nr * 8 + nc] == knight) return 3;
        }
        static constexpr int odr[4] = {1, -1, 0, 0};
        static constexpr int odc[4] = {0, 0, 1, -1};
        static constexpr int ddr[4] = {1, 1, -1, -1};
        static constexpr int ddc[4] = {1, -1, 1, -1};
        uint8_t bishop = by_white ? P_WB : P_BB, rook = by_white ? P_WR : P_BR, queen = by_white ? P_WQ : P_BQ;
        for (int d = 0; d < 4; ++d) {
            for (int step = 1; step < 8; ++step) {
                int nr = r + ddr[d] * step, nc = c + ddc[d] * step;
                if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                uint8_t p = sq[nr * 8 + nc];
                if (p) { if (p == bishop) best = std::min(best, 3); else if (p == queen) best = std::min(best, 9); break; }
            }
            for (int step = 1; step < 8; ++step) {
                int nr = r + odr[d] * step, nc = c + odc[d] * step;
                if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                uint8_t p = sq[nr * 8 + nc];
                if (p) { if (p == rook) best = std::min(best, 5); else if (p == queen) best = std::min(best, 9); break; }
            }
        }
        uint8_t king = by_white ? P_WK : P_BK;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int nr = r + dr, nc = c + dc;
                if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && sq[nr * 8 + nc] == king) best = std::min(best, 100);
            }
        }
        return best;
    }

    int find_lva_on_sq(int s, bool by_white, int& out_sq) const {
        out_sq = -1;
        int r = s >> 3, c = s & 7;
        int pr = by_white ? (r - 1) : (r + 1);
        uint8_t pawn = by_white ? P_WP : P_BP;
        if (pr >= 0 && pr < 8) {
            if (c > 0 && sq[pr * 8 + c - 1] == pawn) { out_sq = pr * 8 + c - 1; return 1; }
            if (c < 7 && sq[pr * 8 + c + 1] == pawn) { out_sq = pr * 8 + c + 1; return 1; }
        }
        static constexpr int ndr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
        static constexpr int ndc[8] = {1, -1, 2, -2, 2, -2, 1, -1};
        uint8_t knight = by_white ? P_WN : P_BN;
        for (int d = 0; d < 8; ++d) {
            int nr = r + ndr[d], nc = c + ndc[d];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && sq[nr * 8 + nc] == knight) {
                out_sq = nr * 8 + nc;
                return 3;
            }
        }
        static constexpr int odr[4] = {1, -1, 0, 0};
        static constexpr int odc[4] = {0, 0, 1, -1};
        static constexpr int ddr[4] = {1, 1, -1, -1};
        static constexpr int ddc[4] = {1, -1, 1, -1};
        uint8_t bishop = by_white ? P_WB : P_BB, rook = by_white ? P_WR : P_BR, queen = by_white ? P_WQ : P_BQ;
        int b_sq = -1, r_sq = -1, q_sq = -1;
        for (int d = 0; d < 4; ++d) {
            for (int step = 1; step < 8; ++step) {
                int nr = r + ddr[d] * step, nc = c + ddc[d] * step;
                if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                uint8_t p = sq[nr * 8 + nc];
                if (p) {
                    if (p == bishop && b_sq < 0) b_sq = nr * 8 + nc;
                    else if (p == queen && q_sq < 0) q_sq = nr * 8 + nc;
                    break;
                }
            }
            for (int step = 1; step < 8; ++step) {
                int nr = r + odr[d] * step, nc = c + odc[d] * step;
                if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                uint8_t p = sq[nr * 8 + nc];
                if (p) {
                    if (p == rook && r_sq < 0) r_sq = nr * 8 + nc;
                    else if (p == queen && q_sq < 0) q_sq = nr * 8 + nc;
                    break;
                }
            }
        }
        if (b_sq >= 0) { out_sq = b_sq; return 3; }
        if (r_sq >= 0) { out_sq = r_sq; return 5; }
        if (q_sq >= 0) { out_sq = q_sq; return 9; }
        uint8_t king = by_white ? P_WK : P_BK;
        if (!is_attacked(s, !by_white)) {
            for (int dr = -1; dr <= 1; ++dr) {
                for (int dc = -1; dc <= 1; ++dc) {
                    if (dr == 0 && dc == 0) continue;
                    int nr = r + dr, nc = c + dc;
                    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && sq[nr * 8 + nc] == king) {
                        out_sq = nr * 8 + nc;
                        return 100;
                    }
                }
            }
        }
        return 999;
    }

    static int see_capture_rec(ChessBoard& b, int s, bool by_white, int depth) {
        if (depth >= 16) return 0;
        int att_sq = -1;
        int att_val = b.find_lva_on_sq(s, by_white, att_sq);
        if (att_sq < 0 || att_val > 100) return 0;
        uint8_t victim = b.sq[s];
        uint8_t attacker = b.sq[att_sq];
        if (ptype(victim) == 6) return 100;
        bool is_promo = (ptype(attacker) == 1 && ((s >> 3) == 0 || (s >> 3) == 7));
        int gain = piece_val_pawns(victim) + (is_promo ? 8 : 0);
        b.sq[att_sq] = P_EMPTY;
        b.sq[s] = is_promo ? uint8_t(5 + (by_white ? 0 : 6)) : attacker;
        int rec = see_capture_rec(b, s, !by_white, depth + 1);
        b.sq[att_sq] = attacker;
        b.sq[s] = victim;
        return (depth == 0) ? (gain - rec) : std::max(0, gain - rec);
    }

    int see_square(int s, bool by_white) const {
        if (!sq[s] || is_color(sq[s], by_white) || ptype(sq[s]) == 6) return 0;
        ChessBoard tmp = *this;
        return see_capture_rec(tmp, s, by_white, 0);
    }

    uint64_t pinned_to_king_mask(bool white) const {
        uint64_t mask = 0;
        int ks = find_king(white);
        if (ks < 0) return 0;
        static constexpr int dr8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
        static constexpr int dc8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
        int kr = ks >> 3, kc = ks & 7;
        for (int d = 0; d < 8; ++d) {
            int first_sq = -1;
            for (int st = 1; st < 8; ++st) {
                int nr = kr + dr8[d] * st, nc = kc + dc8[d] * st;
                if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                int ts = nr * 8 + nc;
                uint8_t tp = sq[ts];
                if (!tp) continue;
                if (first_sq < 0) {
                    if (!is_color(tp, white)) break;
                    first_sq = ts;
                } else {
                    if (is_color(tp, !white)) {
                        uint8_t ept = ptype(tp);
                        bool match = (d < 4) ? (ept == 4 || ept == 5) : (ept == 3 || ept == 5);
                        if (match) mask |= (1ULL << first_sq);
                    }
                    break;
                }
            }
        }
        return mask;
    }

    int attack_count(int s, bool by_white, int cap = 4) const {
        int cnt = 0;
        int r = s >> 3, c = s & 7;
        int pr = by_white ? (r - 1) : (r + 1);
        uint8_t pawn = by_white ? P_WP : P_BP;
        if (pr >= 0 && pr < 8) {
            if (c > 0 && sq[pr * 8 + c - 1] == pawn && ++cnt >= cap) return cap;
            if (c < 7 && sq[pr * 8 + c + 1] == pawn && ++cnt >= cap) return cap;
        }
        static constexpr int ndr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
        static constexpr int ndc[8] = {1, -1, 2, -2, 2, -2, 1, -1};
        uint8_t knight = by_white ? P_WN : P_BN;
        for (int d = 0; d < 8; ++d) {
            int nr = r + ndr[d], nc = c + ndc[d];
            if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && sq[nr * 8 + nc] == knight && ++cnt >= cap) return cap;
        }
        uint8_t king = by_white ? P_WK : P_BK;
        for (int dr = -1; dr <= 1; ++dr) {
            for (int dc = -1; dc <= 1; ++dc) {
                if (dr == 0 && dc == 0) continue;
                int nr = r + dr, nc = c + dc;
                if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && sq[nr * 8 + nc] == king && ++cnt >= cap) return cap;
            }
        }
        static constexpr int odr[4] = {1, -1, 0, 0};
        static constexpr int odc[4] = {0, 0, 1, -1};
        static constexpr int ddr[4] = {1, 1, -1, -1};
        static constexpr int ddc[4] = {1, -1, 1, -1};
        uint8_t rook = by_white ? P_WR : P_BR, queen = by_white ? P_WQ : P_BQ, bishop = by_white ? P_WB : P_BB;
        for (int d = 0; d < 4; ++d) {
            for (int step = 1; step < 8; ++step) {
                int nr = r + odr[d] * step, nc = c + odc[d] * step;
                if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                uint8_t p = sq[nr * 8 + nc];
                if (p) { if ((p == rook || p == queen) && ++cnt >= cap) return cap; break; }
            }
            for (int step = 1; step < 8; ++step) {
                int nr = r + ddr[d] * step, nc = c + ddc[d] * step;
                if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                uint8_t p = sq[nr * 8 + nc];
                if (p) { if ((p == bishop || p == queen) && ++cnt >= cap) return cap; break; }
            }
        }
        return cnt;
    }

    void compute_sq_feat_and_safety(uint8_t feat64[64], uint8_t safety64[64]) const {
        const bool me = white_to_move;
        const uint64_t pins = pinned_to_king_mask(me);
        for (int s = 0; s < 64; ++s) {
            int atk_c = attack_count(s, !me, 4);
            int def_c = attack_count(s, me, 4);
            bool pin = ((pins >> s) & 1ULL) != 0;
            uint8_t p = sq[s];
            bool occ = (p != P_EMPTY);
            bool undef_atk = (occ && ptype(p) != 6 && is_color(p, me) && atk_c > 0 && def_c == 0);
            if (feat64) {
                feat64[s] = static_cast<uint8_t>((atk_c & 7) | ((def_c & 7) << 3) | (pin ? 64 : 0) | (undef_atk ? 128 : 0));
            }
            if (safety64) {
                uint8_t flags = 0;
                if (atk_c > 0) flags |= 1u;
                if (def_c > 0) flags |= 2u;
                if (undef_atk) flags |= 4u;
                if (pin)       flags |= 8u;
                uint8_t see_bucket = 1u; // 0: losing (my piece), 1: even/empty, 2: winning (enemy piece)
                if (occ && ptype(p) != 6) {
                    if (is_color(p, me)) {
                        if (atk_c > 0 && see_square(s, !me) > 0) see_bucket = 0u;
                    } else {
                        if (def_c > 0 && see_square(s, me) > 0) see_bucket = 2u;
                    }
                }
                flags |= static_cast<uint8_t>(see_bucket << 4);
                if (occ) flags |= 64u;
                safety64[s] = flags;
            }
        }
    }

    void compute_sq_safety(uint8_t out64[64]) const {
        compute_sq_feat_and_safety(nullptr, out64);
    }

    int positional_eval_cp() const {
        // Michniewski PST tables (index 0 = a8, index 63 = h1)
        static constexpr int8_t kPstP[64] = {
             0,  0,  0,  0,  0,  0,  0,  0,
            50, 50, 50, 50, 50, 50, 50, 50,
            10, 10, 20, 30, 30, 20, 10, 10,
             5,  5, 10, 25, 25, 10,  5,  5,
             0,  0,  0, 20, 20,  0,  0,  0,
             5, -5,-10,  0,  0,-10, -5,  5,
             5, 10, 10,-20,-20, 10, 10,  5,
             0,  0,  0,  0,  0,  0,  0,  0
        };
        static constexpr int8_t kPstN[64] = {
           -50,-40,-30,-30,-30,-30,-40,-50,
           -40,-20,  0,  0,  0,  0,-20,-40,
           -30,  0, 10, 15, 15, 10,  0,-30,
           -30,  5, 15, 20, 20, 15,  5,-30,
           -30,  0, 15, 20, 20, 15,  0,-30,
           -30,  5, 10, 15, 15, 10,  5,-30,
           -40,-20,  0,  5,  5,  0,-20,-40,
           -50,-40,-30,-30,-30,-30,-40,-50
        };
        static constexpr int8_t kPstB[64] = {
           -20,-10,-10,-10,-10,-10,-10,-20,
           -10,  0,  0,  0,  0,  0,  0,-10,
           -10,  0,  5, 10, 10,  5,  0,-10,
           -10,  5,  5, 10, 10,  5,  5,-10,
           -10,  0, 10, 10, 10, 10,  0,-10,
           -10, 10, 10, 10, 10, 10, 10,-10,
           -10,  5,  0,  0,  0,  0,  5,-10,
           -20,-10,-10,-10,-10,-10,-10,-20
        };
        static constexpr int8_t kPstR[64] = {
             0,  0,  0,  0,  0,  0,  0,  0,
             5, 10, 10, 10, 10, 10, 10,  5,
            -5,  0,  0,  0,  0,  0,  0, -5,
            -5,  0,  0,  0,  0,  0,  0, -5,
            -5,  0,  0,  0,  0,  0,  0, -5,
            -5,  0,  0,  0,  0,  0,  0, -5,
            -5,  0,  0,  0,  0,  0,  0, -5,
             0,  0,  0,  5,  5,  0,  0,  0
        };
        static constexpr int8_t kPstQ[64] = {
           -20,-10,-10, -5, -5,-10,-10,-20,
           -10,  0,  0,  0,  0,  0,  0,-10,
           -10,  0,  5,  5,  5,  5,  0,-10,
            -5,  0,  5,  5,  5,  5,  0, -5,
             0,  0,  5,  5,  5,  5,  0, -5,
           -10,  5,  5,  5,  5,  5,  0,-10,
           -10,  0,  5,  0,  0,  0,  0,-10,
           -20,-10,-10, -5, -5,-10,-10,-20
        };
        static constexpr int8_t kPstKMg[64] = {
           -30,-40,-40,-50,-50,-40,-40,-30,
           -30,-40,-40,-50,-50,-40,-40,-30,
           -30,-40,-40,-50,-50,-40,-40,-30,
           -30,-40,-40,-50,-50,-40,-40,-30,
           -20,-30,-30,-40,-40,-30,-30,-20,
           -10,-20,-20,-20,-20,-20,-20,-10,
            20, 20,  0,  0,  0,  0, 20, 20,
            20, 30, 10,  0,  0, 10, 30, 20
        };
        static constexpr int8_t kPstKEg[64] = {
           -50,-40,-30,-20,-20,-30,-40,-50,
           -30,-20,-10,  0,  0,-10,-20,-30,
           -30,-10, 20, 30, 30, 20,-10,-30,
           -30,-10, 30, 40, 40, 30,-10,-30,
           -30,-10, 30, 40, 40, 30,-10,-30,
           -30,-10, 20, 30, 30, 20,-10,-30,
           -30,-30,  0,  0,  0,  0,-30,-30,
           -50,-30,-30,-30,-30,-30,-30,-50
        };
        static constexpr int dr8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
        static constexpr int dc8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
        static constexpr int ndr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
        static constexpr int ndc[8] = {1, -1, 2, -2, 2, -2, 1, -1};
        const bool eg = is_endgame();
        int score = 0;
        for (int s = 0; s < 64; ++s) {
            uint8_t p = sq[s];
            if (!p) continue;
            bool w = is_white(p);
            uint8_t pt = ptype(p);
            int r = s >> 3, c = s & 7;
            int idx = w ? ((7 - r) * 8 + c) : (r * 8 + c);
            int v = piece_val_cp(p);
            if (pt == 1) v += kPstP[idx];
            else if (pt == 2) v += kPstN[idx];
            else if (pt == 3) v += kPstB[idx];
            else if (pt == 4) v += kPstR[idx];
            else if (pt == 5) v += kPstQ[idx];
            else v += eg ? kPstKEg[idx] : kPstKMg[idx];

            // Lightweight pseudo-mobility bonus (cp)
            int mob = 0;
            if (pt == 2) {
                for (int d = 0; d < 8; ++d) {
                    int nr = r + ndr[d], nc = c + ndc[d];
                    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8 && !is_color(sq[nr * 8 + nc], w)) ++mob;
                }
                v += mob * 4;
            } else if (pt == 3 || pt == 4 || pt == 5) {
                int d0 = (pt == 3) ? 4 : 0, d1 = (pt == 4) ? 4 : 8;
                for (int d = d0; d < d1; ++d) {
                    for (int st = 1; st < 8; ++st) {
                        int nr = r + dr8[d] * st, nc = c + dc8[d] * st;
                        if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                        uint8_t tp = sq[nr * 8 + nc];
                        if (is_color(tp, w)) break;
                        ++mob;
                        if (tp) break;
                    }
                }
                v += mob * ((pt == 3) ? 4 : ((pt == 4) ? 2 : 1));
            }
            score += w ? v : -v;
        }
        return white_to_move ? score : -score;
    }

    struct ThreatInfo {
        uint16_t threat_sq_tok = tok::THREAT_NONE;
        uint16_t threat_type_tok = tok::TAC_NONE;
    };

    ThreatInfo detect_tactical_threat() const {
        ThreatInfo ti;
        const bool me = white_to_move;
        const int my_king = find_king(me);
        if (my_king >= 0 && is_attacked(my_king, !me)) {
            ti.threat_sq_tok = static_cast<uint16_t>(tok::THREAT_BASE + my_king);
            ti.threat_type_tok = tok::TAC_CHECK;
            return ti;
        }
        static constexpr int dr8[8] = {1, -1, 0, 0, 1, 1, -1, -1};
        static constexpr int dc8[8] = {0, 0, 1, -1, 1, -1, 1, -1};
        static constexpr int ndr[8] = {2, 2, 1, 1, -1, -1, -2, -2};
        static constexpr int ndc[8] = {1, -1, 2, -2, 2, -2, 1, -1};

        // 1) Fork: enemy piece attacking >= 2 friendly targets (higher value or undefended) with at least one >= minor
        int fork_sq = -1, fork_val = 0;
        for (int s = 0; s < 64; ++s) {
            uint8_t ep = sq[s];
            if (!is_color(ep, !me)) continue;
            uint8_t ept = ptype(ep);
            if (ept == 6) continue;
            int ev = piece_val_pawns(ep);
            int r = s >> 3, c = s & 7;
            int hit_cnt = 0, max_tv = 0, best_t = -1;
            auto consider = [&](int ts) {
                uint8_t tp = sq[ts];
                if (!is_color(tp, me)) return;
                int tv = piece_val_pawns(tp);
                if (tv > ev || !is_attacked(ts, me)) {
                    ++hit_cnt;
                    if (tv > max_tv) { max_tv = tv; best_t = ts; }
                }
            };
            if (ept == 1) {
                int pr = (!me) ? (r + 1) : (r - 1);
                if (pr >= 0 && pr < 8) {
                    if (c > 0) consider(pr * 8 + c - 1);
                    if (c < 7) consider(pr * 8 + c + 1);
                }
            } else if (ept == 2) {
                for (int d = 0; d < 8; ++d) {
                    int nr = r + ndr[d], nc = c + ndc[d];
                    if (nr >= 0 && nr < 8 && nc >= 0 && nc < 8) consider(nr * 8 + nc);
                }
            } else {
                int d0 = (ept == 3) ? 4 : 0, d1 = (ept == 4) ? 4 : 8;
                for (int d = d0; d < d1; ++d) {
                    for (int st = 1; st < 8; ++st) {
                        int nr = r + dr8[d] * st, nc = c + dc8[d] * st;
                        if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                        int ts = nr * 8 + nc;
                        if (sq[ts]) { consider(ts); break; }
                    }
                }
            }
            if (hit_cnt >= 2 && max_tv >= 3 && max_tv > fork_val) {
                fork_val = max_tv;
                fork_sq = best_t;
            }
        }
        if (fork_sq >= 0) {
            ti.threat_sq_tok = static_cast<uint16_t>(tok::THREAT_BASE + fork_sq);
            ti.threat_type_tok = tok::TAC_FORK;
            return ti;
        }

        // 2) Pin: friendly piece pinned to friendly King or Queen by enemy slider
        int pin_sq = -1, pin_val = 0;
        for (int as = 0; as < 64; ++as) {
            uint8_t ap = sq[as];
            if (!is_color(ap, me)) continue;
            uint8_t apt = ptype(ap);
            if (apt != 6 && apt != 5) continue;
            int av = piece_val_pawns(ap);
            int ar = as >> 3, ac = as & 7;
            for (int d = 0; d < 8; ++d) {
                int first_sq = -1;
                for (int st = 1; st < 8; ++st) {
                    int nr = ar + dr8[d] * st, nc = ac + dc8[d] * st;
                    if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                    int ts = nr * 8 + nc;
                    uint8_t tp = sq[ts];
                    if (!tp) continue;
                    if (first_sq < 0) {
                        if (!is_color(tp, me) || piece_val_pawns(tp) >= av) break;
                        first_sq = ts;
                    } else {
                        if (is_color(tp, !me)) {
                            uint8_t ept = ptype(tp);
                            bool match = (d < 4) ? (ept == 4 || ept == 5) : (ept == 3 || ept == 5);
                            if (match) {
                                int fv = piece_val_pawns(sq[first_sq]);
                                if (fv > pin_val) { pin_val = fv; pin_sq = first_sq; }
                            }
                        }
                        break;
                    }
                }
            }
        }
        if (pin_sq >= 0) {
            ti.threat_sq_tok = static_cast<uint16_t>(tok::THREAT_BASE + pin_sq);
            ti.threat_type_tok = tok::TAC_PIN;
            return ti;
        }

        // 3) Skewer: enemy slider attacks high-value friendly piece with smaller valuable/undefended piece behind it
        int sk_sq = -1, sk_val = 0;
        for (int es = 0; es < 64; ++es) {
            uint8_t ep = sq[es];
            if (!is_color(ep, !me)) continue;
            uint8_t ept = ptype(ep);
            if (ept != 3 && ept != 4 && ept != 5) continue;
            int d0 = (ept == 3) ? 4 : 0, d1 = (ept == 4) ? 4 : 8;
            int er = es >> 3, ec = es & 7;
            for (int d = d0; d < d1; ++d) {
                int front_sq = -1;
                for (int st = 1; st < 8; ++st) {
                    int nr = er + dr8[d] * st, nc = ec + dc8[d] * st;
                    if (nr < 0 || nr > 7 || nc < 0 || nc > 7) break;
                    int ts = nr * 8 + nc;
                    uint8_t tp = sq[ts];
                    if (!tp) continue;
                    if (front_sq < 0) {
                        if (!is_color(tp, me) || piece_val_pawns(tp) < 5) break;
                        front_sq = ts;
                    } else {
                        if (is_color(tp, me)) {
                            int fv = piece_val_pawns(sq[front_sq]);
                            int bv = piece_val_pawns(tp);
                            if (fv > bv && (bv >= 3 || !is_attacked(ts, me)) && fv > sk_val) {
                                sk_val = fv;
                                sk_sq = front_sq;
                            }
                        }
                        break;
                    }
                }
            }
        }
        if (sk_sq >= 0) {
            ti.threat_sq_tok = static_cast<uint16_t>(tok::THREAT_BASE + sk_sq);
            ti.threat_type_tok = tok::TAC_SKEWER;
            return ti;
        }

        // 4) Hanging piece: undefended or attacked by strictly cheaper piece
        int hang_sq = -1, hang_val = 0;
        for (int s = 0; s < 64; ++s) {
            uint8_t p = sq[s];
            if (!is_color(p, me) || ptype(p) == 6) continue;
            if (!is_attacked(s, !me)) continue;
            int v = piece_val_pawns(p);
            int ma = min_attacker_val(s, !me);
            if ((!is_attacked(s, me) || ma < v) && v > hang_val) {
                hang_val = v;
                hang_sq = s;
            }
        }
        if (hang_sq >= 0) {
            ti.threat_sq_tok = static_cast<uint16_t>(tok::THREAT_BASE + hang_sq);
            ti.threat_type_tok = tok::TAC_HANG;
            return ti;
        }

        ti.threat_sq_tok = find_threat_sq();
        ti.threat_type_tok = tok::TAC_NONE;
        return ti;
    }

    static float qsearch_material(const ChessBoard& b, int depth, float alpha, float beta) {
        float stand_pat = static_cast<float>(b.material_diff_stm());
        if (depth <= 0) return stand_pat;
        if (stand_pat >= beta) return beta;
        if (stand_pat > alpha) alpha = stand_pat;

        auto legal = b.generate_legal();
        if (legal.empty()) return b.in_check(b.white_to_move) ? -100.0f : 0.0f;

        std::vector<std::pair<int, Move>> caps;
        caps.reserve(legal.size());
        for (const auto& m : legal) {
            if ((m.flags & 3) != 0 || m.promo != 0) caps.push_back({b.mvv_lva_score(m), m});
        }
        if (caps.empty()) return stand_pat;
        std::sort(caps.begin(), caps.end(), [](const auto& a, const auto& c) { return a.first > c.first; });

        for (const auto& [sc, m] : caps) {
            (void)sc;
            ChessBoard nb = b;
            nb.make_move(m);
            float score = -qsearch_material(nb, depth - 1, -beta, -alpha);
            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    }

    uint16_t classify_trade(const Move& m) const {
        const bool me = white_to_move;
        const bool is_cap = (m.flags & 3) != 0;
        const bool is_tact = is_cap || m.promo != 0;
        ChessBoard nb = *this;
        nb.make_move(m);
        if (is_tact) {
            int mat_before = material_diff_stm();
            float q_after = -qsearch_material(nb, 4, -1e9f, 1e9f);
            float gain = q_after - static_cast<float>(mat_before);
            if (is_cap && !nb.is_attacked(m.to, !me) && gain >= 0.5f) return tok::TRD_TAKE_FREE;
            if (gain >= 0.5f) return tok::TRD_GOOD;
            if (gain <= -0.5f) return tok::TRD_BAD;
            return tok::TRD_EQ;
        }
        if (in_check(me)) return tok::TRD_EVADE;
        int fpt = ptype(sq[m.from]);
        int fv = piece_val_pawns(sq[m.from]);
        if (fpt != 6 && is_attacked(m.from, !me)) {
            bool was_bad = !is_attacked(m.from, me) || min_attacker_val(m.from, !me) < fv;
            if (was_bad) {
                bool now_atk = nb.is_attacked(m.to, !me);
                bool now_safe = !now_atk || (nb.is_attacked(m.to, me) && nb.min_attacker_val(m.to, !me) >= fv);
                if (now_safe) return tok::TRD_EVADE;
            }
        }
        for (int s = 0; s < 64; ++s) {
            if (s == m.from) continue;
            uint8_t p = sq[s];
            if (!is_color(p, me) || ptype(p) == 6) continue;
            if (!is_attacked(s, !me)) continue;
            int v = piece_val_pawns(p);
            bool was_bad = !is_attacked(s, me) || min_attacker_val(s, !me) < v;
            if (!was_bad) continue;
            if (!nb.is_attacked(s, !me) || nb.is_attacked(s, me)) return tok::TRD_DEFEND;
        }
        return tok::TRD_QUIET;
    }

    int static_eval_move_1ply(const Move& m) const {
        static constexpr int kVal[7] = {0, 1, 3, 3, 5, 9, 0};
        int score = 0;
        if (m.flags & 1) {
            int victim = (m.flags & 2) ? 1 : kVal[ptype(sq[m.to])];
            int attacker = kVal[ptype(sq[m.from])];
            score += victim * 20 - attacker * 2;
        }
        if (m.promo) score += kVal[m.promo] * 18;
        if (m.flags & 4) score += 12;
        ChessBoard after = *this;
        after.make_move(m);
        if (after.in_check(after.white_to_move)) score += 15;
        if (after.is_attacked(m.to, after.white_to_move)) {
            score -= kVal[ptype(after.sq[m.to])] * 8;
        }
        score += (-after.material_diff_stm()) * 5;
        return score;
    }

    void encode_input(uint16_t elo_tok, uint16_t clk_tok,
                      const std::array<uint16_t, 4>& last4,
                      uint16_t* out78) const {
        for (int i = 0; i < 64; ++i) out78[i] = static_cast<uint16_t>(tok::PIECE_BASE + sq[i]);
        out78[64] = white_to_move ? tok::W_TURN : tok::B_TURN;
        out78[65] = (castling & 1) ? tok::CK_1 : tok::CK_0;
        out78[66] = (castling & 2) ? tok::CQ_1 : tok::CQ_0;
        out78[67] = (castling & 4) ? tok::ck_1 : tok::ck_0;
        out78[68] = (castling & 8) ? tok::cq_1 : tok::cq_0;
        out78[69] = (ep_sq >= 0) ? static_cast<uint16_t>(tok::EP_BASE + (ep_sq & 7)) : tok::NO_EP;
        out78[70] = elo_tok;
        out78[71] = clk_tok;
        out78[72] = tok::LAST4;
        for (int i = 0; i < 4; ++i) out78[73 + i] = last4[i];
        out78[77] = tok::THINK_OPEN;
    }

    void from_input_tokens(const uint16_t* in78) {
        std::memset(sq, 0, sizeof(sq));
        for (int i = 0; i < 64; ++i) {
            int p = int(in78[i]) - int(tok::PIECE_BASE);
            sq[i] = (p >= 0 && p <= 12) ? uint8_t(p) : 0;
        }
        white_to_move = (in78[64] == tok::W_TURN);
        castling = 0;
        if (in78[65] == tok::CK_1) castling |= 1;
        if (in78[66] == tok::CQ_1) castling |= 2;
        if (in78[67] == tok::ck_1) castling |= 4;
        if (in78[68] == tok::cq_1) castling |= 8;
        if (in78[69] >= tok::EP_BASE && in78[69] < tok::NO_EP) {
            int file = int(in78[69]) - int(tok::EP_BASE);
            ep_sq = int8_t((white_to_move ? 5 : 2) * 8 + file);
        } else {
            ep_sq = -1;
        }
        halfmove = 0;
        fullmove = 1;
    }

    void encode_input_v5(uint16_t elo_tok, uint16_t clk_tok, int rep_cnt,
                         const std::array<uint16_t, tok::LAST12_LEN_V5>& last12,
                         uint16_t* out95, uint8_t* feat64_out = nullptr) const {
        for (int i = 0; i < tok::MEM_COUNT; ++i) out95[i] = static_cast<uint16_t>(tok::MEM_BASE + i);
        for (int i = 0; i < 64; ++i) out95[tok::BOARD_OFF_V5 + i] = static_cast<uint16_t>(tok::PIECE_BASE + sq[i]);
        out95[tok::TURN_IDX_V5]      = white_to_move ? tok::W_TURN : tok::B_TURN;
        out95[tok::CASTLE_IDX_V5 + 0] = (castling & 1) ? tok::CK_1 : tok::CK_0;
        out95[tok::CASTLE_IDX_V5 + 1] = (castling & 2) ? tok::CQ_1 : tok::CQ_0;
        out95[tok::CASTLE_IDX_V5 + 2] = (castling & 4) ? tok::ck_1 : tok::ck_0;
        out95[tok::CASTLE_IDX_V5 + 3] = (castling & 8) ? tok::cq_1 : tok::cq_0;
        out95[tok::EP_IDX_V5]        = (ep_sq >= 0) ? static_cast<uint16_t>(tok::EP_BASE + (ep_sq & 7)) : tok::NO_EP;
        out95[tok::ELO_IDX_V5]       = elo_tok;
        out95[tok::CLK_IDX_V5]       = clk_tok;
        int rc = std::max(0, std::min(2, rep_cnt));
        out95[tok::REP_IDX_V5]       = static_cast<uint16_t>(tok::REP_BASE + rc);
        for (int i = 0; i < tok::LAST12_LEN_V5; ++i) out95[tok::LAST12_OFF_V5 + i] = last12[i];
        out95[93] = tok::LAST4;
        out95[94] = tok::THINK_OPEN;
        if (feat64_out) compute_sq_feat_and_safety(feat64_out, nullptr);
    }

    void from_input_tokens_v5(const uint16_t* in95) {
        std::memset(sq, 0, sizeof(sq));
        for (int i = 0; i < 64; ++i) {
            int p = int(in95[tok::BOARD_OFF_V5 + i]) - int(tok::PIECE_BASE);
            sq[i] = (p >= 0 && p <= 12) ? uint8_t(p) : 0;
        }
        white_to_move = (in95[tok::TURN_IDX_V5] == tok::W_TURN);
        castling = 0;
        if (in95[tok::CASTLE_IDX_V5 + 0] == tok::CK_1) castling |= 1;
        if (in95[tok::CASTLE_IDX_V5 + 1] == tok::CQ_1) castling |= 2;
        if (in95[tok::CASTLE_IDX_V5 + 2] == tok::ck_1) castling |= 4;
        if (in95[tok::CASTLE_IDX_V5 + 3] == tok::cq_1) castling |= 8;
        if (in95[tok::EP_IDX_V5] >= tok::EP_BASE && in95[tok::EP_IDX_V5] < tok::NO_EP) {
            int file = int(in95[tok::EP_IDX_V5]) - int(tok::EP_BASE);
            ep_sq = int8_t((white_to_move ? 5 : 2) * 8 + file);
        } else {
            ep_sq = -1;
        }
        halfmove = 0;
        fullmove = 1;
    }

    uint64_t zobrist_hash() const {
        struct ZobTbl {
            uint64_t pc[13][64]{};
            uint64_t turn = 0;
            uint64_t cas[16]{};
            uint64_t ep[8]{};
            ZobTbl() {
                uint64_t s = 0x9E3779B97F4A7C15ULL;
                auto next = [&]() {
                    s += 0x9E3779B97F4A7C15ULL;
                    uint64_t z = s;
                    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                    return z ^ (z >> 31);
                };
                for (int p = 0; p < 13; ++p) for (int q = 0; q < 64; ++q) pc[p][q] = next();
                turn = next();
                for (int c = 0; c < 16; ++c) cas[c] = next();
                for (int f = 0; f < 8; ++f) ep[f] = next();
            }
        };
        static const ZobTbl z;
        uint64_t h = z.cas[castling & 15];
        for (int s = 0; s < 64; ++s) if (sq[s]) h ^= z.pc[sq[s]][s];
        if (!white_to_move) h ^= z.turn;
        if (ep_sq >= 0) h ^= z.ep[ep_sq & 7];
        return h;
    }
};

// ============================================================================
// 3. Aligned Buffer, Spin-Barrier ThreadPool, Fast Math & Quantization
// ============================================================================
template <typename T>
struct AlignedVec {
    T* data_ptr = nullptr;
    size_t len = 0;

    AlignedVec() = default;
    explicit AlignedVec(size_t n, T val = T{}) { resize(n, val); }
    ~AlignedVec() { std::free(data_ptr); }
    AlignedVec(const AlignedVec&) = delete;
    AlignedVec& operator=(const AlignedVec&) = delete;
    AlignedVec(AlignedVec&& o) noexcept : data_ptr(o.data_ptr), len(o.len) {
        o.data_ptr = nullptr;
        o.len = 0;
    }
    AlignedVec& operator=(AlignedVec&& o) noexcept {
        if (this != &o) {
            std::free(data_ptr);
            data_ptr = o.data_ptr;
            len = o.len;
            o.data_ptr = nullptr;
            o.len = 0;
        }
        return *this;
    }

    void resize(size_t n, T val = T{}) {
        std::free(data_ptr);
        data_ptr = nullptr;
        len = n;
        if (n == 0) return;
        size_t bytes = n * sizeof(T);
        size_t rounded = (bytes + 31) & ~size_t(31);
#if defined(ESP_PLATFORM)
        void* raw = nullptr;
        if (posix_memalign(&raw, 32, rounded) == 0) data_ptr = static_cast<T*>(raw);
#else
        data_ptr = static_cast<T*>(std::aligned_alloc(32, rounded));
#endif
        if (!data_ptr) std::abort();
        if (bytes < rounded) std::memset(reinterpret_cast<uint8_t*>(data_ptr) + bytes, 0, rounded - bytes);
        if constexpr (std::is_trivially_copyable_v<T>) {
            if (val == T{}) {
                std::memset(data_ptr, 0, bytes);
                return;
            }
        }
        std::fill(data_ptr, data_ptr + n, val);
    }

    size_t size() const { return len; }
    size_t bytes() const { return len * sizeof(T); }
    T* ptr() { return data_ptr; }
    const T* ptr() const { return data_ptr; }
    T& operator[](size_t i) { return data_ptr[i]; }
    const T& operator[](size_t i) const { return data_ptr[i]; }
};

// Fast 0-ply safety filter shared by PC bitloop_engine and ESP32-S3 bl19_s3:
// mate-in-1 > top-5 <M> logits with repetition, opp mate-in-1, and SEE/qsearch blunder penalties.
inline size_t select_fast0_move(const ChessBoard& board,
                                const std::vector<Move>& legal,
                                const std::vector<float>& mv_logits,
                                const std::vector<uint64_t>& pos_history,
                                bool& out_forced_mate) {
    out_forced_mate = false;
    if (legal.size() <= 1 || mv_logits.size() != legal.size()) return 0;
    for (size_t i = 0; i < legal.size(); ++i) {
        ChessBoard nb = board;
        nb.make_move(legal[i]);
        if (nb.in_check(nb.white_to_move) && nb.generate_legal().empty()) {
            out_forced_mate = true;
            return i;
        }
    }
    std::vector<size_t> order(legal.size());
    for (size_t i = 0; i < legal.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return mv_logits[a] > mv_logits[b]; });

    const float mat_before = static_cast<float>(board.material_diff_stm());
    auto allows_opp_mate1 = [](const ChessBoard& nb, const std::vector<Move>& opp) -> bool {
        for (const auto& om : opp) {
            ChessBoard b2 = nb;
            b2.make_move(om);
            if (b2.in_check(b2.white_to_move) && b2.generate_legal().empty()) return true;
        }
        return false;
    };

    const size_t top_k = std::min<size_t>(5, order.size());
    size_t best_idx = order[0];
    float best_sc = -1e30f;
    bool all_opp_m1 = true;
    for (size_t k = 0; k < top_k; ++k) {
        size_t idx = order[k];
        ChessBoard nb = board;
        nb.make_move(legal[idx]);
        float pen = 0.0f;
        uint64_t nh = nb.zobrist_hash();
        int rep_hits = static_cast<int>(std::count(pos_history.begin(), pos_history.end(), nh));
        if (rep_hits > 0 && mat_before > -3.0f) pen -= 12.0f * static_cast<float>(rep_hits);
        auto opp = nb.generate_legal();
        if (opp.empty()) {
            all_opp_m1 = false;
            if (mat_before >= 3.0f) pen -= 15.0f;
        } else if (allows_opp_mate1(nb, opp)) {
            pen -= 100.0f;
        } else {
            all_opp_m1 = false;
            float q_after = -ChessBoard::qsearch_material(nb, 2, -1e9f, 1e9f);
            float delta = q_after - mat_before;
            if (delta <= -2.0f) pen -= (10.0f - delta);
        }
        float sc = mv_logits[idx] + pen;
        if (sc > best_sc) { best_sc = sc; best_idx = idx; }
    }
    if (all_opp_m1) {
        for (size_t k = top_k; k < order.size(); ++k) {
            ChessBoard nb = board;
            nb.make_move(legal[order[k]]);
            auto opp = nb.generate_legal();
            if (opp.empty() || !allows_opp_mate1(nb, opp)) return order[k];
        }
    }
    return best_idx;
}

// Shared PUCT constants, ECO-30 openings, mate solvers & leaf eval (bitloop_engine + rl_engine).
inline constexpr float PUCT_T = 2.0f;
inline constexpr float PUCT_CPUCT = 1.25f;
inline constexpr int PUCT_ROOT_K = 6;
inline constexpr int PUCT_CHILD_K = 4;
inline constexpr float PUCT_INJ_FLOOR = 0.08f;
inline constexpr float PUCT_REP_CONTEMPT = -0.15f;

struct EcoOpening { const char* name; const char* moves; };
inline constexpr EcoOpening kEco30[30] = {
    {"Italian",        "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5"},
    {"RuyLopez",       "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6"},
    {"SicilianOpen",   "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4"},
    {"French",         "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6"},
    {"CaroKann",       "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4"},
    {"QGD",            "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6"},
    {"KingsIndian",    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7"},
    {"English",        "c2c4 e7e5 b1c3 g8f6 g2g3 d7d5"},
    {"Scandinavian",   "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5"},
    {"London",         "d2d4 d7d5 g1f3 g8f6 c1f4 c7c5"},
    {"TwoKnights",     "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"},
    {"Petrov",         "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6"},
    {"Scotch",         "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4"},
    {"FourKnights",    "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6"},
    {"Vienna",         "e2e4 e7e5 b1c3 g8f6 f2f4 d7d5"},
    {"SicilianAccDr",  "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4"},
    {"SicilianKan",    "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4"},
    {"SicilianAlapin", "e2e4 c7c5 c2c3 d7d5 e4d5 d8d5"},
    {"SicilianClosed", "e2e4 c7c5 b1c3 b8c6 g2g3 g7g6"},
    {"FrenchAdvance",  "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5"},
    {"CaroAdvance",    "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5"},
    {"Pirc",           "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6"},
    {"Alekhine",       "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6"},
    {"Slav",           "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6"},
    {"QGA",            "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6"},
    {"NimzoIndian",    "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4"},
    {"Grunfeld",       "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5"},
    {"Dutch",          "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6"},
    {"Reti",           "g1f3 d7d5 c2c4 d5d4 b2b4 c7c5"},
    {"EnglishSym",     "c2c4 c7c5 b1c3 b8c6 g2g3 g7g6"},
};

inline float opp_king_edge_dist(const ChessBoard& b) {
    uint8_t opp_k = b.white_to_move ? P_BK : P_WK;
    for (int sq = 0; sq < 64; ++sq) {
        if (b.sq[sq] == opp_k) {
            int r = sq >> 3, c = sq & 7;
            int d_edge = std::min(std::min(r, 7 - r), std::min(c, 7 - c));
            return static_cast<float>(3 - d_edge) / 3.0f;
        }
    }
    return 0.0f;
}

inline int manhattan_king_dist(const ChessBoard& b) {
    int wk = -1, bk = -1;
    for (int sq = 0; sq < 64; ++sq) {
        if (b.sq[sq] == P_WK) wk = sq;
        else if (b.sq[sq] == P_BK) bk = sq;
    }
    if (wk < 0 || bk < 0) return 7;
    return std::abs((wk >> 3) - (bk >> 3)) + std::abs((wk & 7) - (bk & 7));
}

inline bool find_mate_in_1(const ChessBoard& board, const std::vector<Move>& legal, Move& out) {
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

inline bool find_mate_in_2(const ChessBoard& board, const std::vector<Move>& legal, Move& out) {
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
            auto l3 = b2.generate_legal();
            if (!find_mate_in_1(b2, l3, dummy)) { all_mate = false; break; }
        }
        if (all_mate) { out = m1; return true; }
    }
    return false;
}

// Shared leaf eval blending for Gen-5 BL19/BL20 (mode: 0=legacy, 1=q, 2=qpos, 3=full).
inline float eval_leaf_v5_mode(const ChessBoard& board, float q_mat, float val_head, bool has_val_head, int mode) {
    float qv = std::tanh(q_mat / 6.0f);
    float val = 0.0f;
    if (mode == 1) {
        val = qv;
    } else if (mode == 0) {
        val = 0.85f * qv;
    } else {
        float pv = std::tanh(static_cast<float>(board.positional_eval_cp()) / 400.0f);
        if (mode == 3 && has_val_head) val = 0.30f * val_head + 0.50f * qv + 0.20f * pv;
        else val = 0.73f * qv + 0.27f * pv;
    }
    if (q_mat >= 3.0f) val += 0.04f * opp_king_edge_dist(board);
    if (q_mat >= 5.0f) val += 0.03f * static_cast<float>(14 - manhattan_king_dist(board)) / 14.0f;
    return std::max(-0.90f, std::min(0.90f, val));
}

class ThreadPool {
public:
    explicit ThreadPool(int n_threads = 1) { init(n_threads); }
    ~ThreadPool() { shutdown(); }
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    void init(int n_threads) {
        shutdown();
        n_ = std::max(1, n_threads);
        stop_.store(false, std::memory_order_relaxed);
        gen_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        if (n_ <= 1) return;
        workers_.reserve(n_ - 1);
        for (int t = 1; t < n_; ++t) {
            workers_.emplace_back([this, t]() {
                uint64_t seen = 0;
                while (true) {
                    while (gen_.load(std::memory_order_acquire) == seen) cpu_relax();
                    seen = gen_.load(std::memory_order_relaxed);
                    if (stop_.load(std::memory_order_relaxed)) return;
                    task_(t, n_);
                    done_.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void shutdown() {
        if (workers_.empty()) return;
        stop_.store(true, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        for (auto& w : workers_) w.join();
        workers_.clear();
        n_ = 1;
    }

    int size() const { return n_; }

    template <typename Fn>
    void run(Fn&& fn) {
        if (n_ <= 1) { fn(0, 1); return; }
        task_ = std::ref(fn);
        done_.store(0, std::memory_order_relaxed);
        gen_.fetch_add(1, std::memory_order_release);
        fn(0, n_);
        while (done_.load(std::memory_order_acquire) != n_ - 1) cpu_relax();
    }

private:
    static inline void cpu_relax() {
#if BITLOOP_HAS_AVX2
        _mm_pause();
#else
        std::this_thread::yield();
#endif
    }
    int n_ = 1;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> done_{0};
    std::atomic<bool> stop_{false};
    std::function<void(int, int)> task_;
    std::vector<std::thread> workers_;
};

static inline float fast_exp_scalar(float x) {
    x = std::max(-87.0f, std::min(87.0f, x));
    float t = x * 1.4426950408889634f;
    float n = std::nearbyint(t);
    float r = x - n * 0.6931471805599453f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    int32_t e = (static_cast<int32_t>(n) + 127) << 23;
    float pow2n;
    std::memcpy(&pow2n, &e, sizeof(float));
    return p * pow2n;
}

inline float silu(float x) { return x / (1.0f + fast_exp_scalar(-x)); }
inline float sigmoid(float x) { return 1.0f / (1.0f + fast_exp_scalar(-x)); }

#if BITLOOP_HAS_AVX2
static inline __m256 fast_exp_avx2(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-87.0f), _mm256_min_ps(_mm256_set1_ps(87.0f), x));
    __m256 t = _mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f));
    __m256 n = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.6931471805599453f), x);
    __m256 p = _mm256_set1_ps(0.00833333f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.04166667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

static inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    return _mm_cvtsi128_si32(s);
}
#endif

static inline void swiglu_inplace(float* gate, const float* up, size_t n) {
    size_t i = 0;
#if BITLOOP_HAS_AVX2
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, fast_exp_avx2(_mm256_sub_ps(zero, g))));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(_mm256_mul_ps(g, sig), u));
    }
#endif
    for (; i < n; ++i) gate[i] = silu(gate[i]) * up[i];
}

static inline void rms_norm(const float* x, const float* weight, float* out, int32_t n, float eps = 1e-5f) {
    float ss = 0.0f;
    for (int32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    if (weight) {
        for (int32_t i = 0; i < n; ++i) out[i] = x[i] * inv_rms * weight[i];
    } else {
        for (int32_t i = 0; i < n; ++i) out[i] = x[i] * inv_rms;
    }
}

static inline void apply_rope(float* vec, int32_t n_heads, int32_t head_dim, int32_t pos, float theta) {
    for (int32_t h = 0; h < n_heads; ++h) {
        float* v = vec + h * head_dim;
        for (int32_t i = 0; i < head_dim; i += 2) {
            float freq = 1.0f / std::pow(theta, static_cast<float>(i) / static_cast<float>(head_dim));
            float ang = static_cast<float>(pos) * freq;
            float c = std::cos(ang), s = std::sin(ang);
            float v0 = v[i], v1 = v[i + 1];
            v[i]     = v0 * c - v1 * s;
            v[i + 1] = v0 * s + v1 * c;
        }
    }
}

static inline float quantize_absmax_i8(const float* x, int32_t in_dim, int32_t in_pad,
                                       int8_t* dst, int32_t& x_sum_out) {
    float amax = 0.0f;
    int32_t i = 0;
#if BITLOOP_HAS_AVX2
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    for (; i + 8 <= in_dim; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(x + i), abs_mask));
    }
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    amax = _mm_cvtss_f32(m128);
#endif
    for (; i < in_dim; ++i) {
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
    i = 0;
#if BITLOOP_HAS_AVX2
    const __m256 vinv = _mm256_set1_ps(inv);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmaxi = _mm256_set1_epi32(127);
    __m256i vsum = _mm256_setzero_si256();
    for (; i + 32 <= in_dim; i += 32) {
        __m256i q0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i + 0),  vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i q1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8),  vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i q2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i + 16), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i q3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i + 24), vinv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        q0 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmaxi, q0));
        q1 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmaxi, q1));
        q2 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmaxi, q2));
        q3 = _mm256_max_epi32(vmin, _mm256_min_epi32(vmaxi, q3));
        vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
        __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
        __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q2, q3), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8));
    }
    sum = hsum_epi32(vsum);
#endif
    for (; i < in_dim; ++i) {
        int32_t q = std::max(int32_t(-127), std::min(int32_t(127), static_cast<int32_t>(std::lrintf(x[i] * inv))));
        dst[i] = static_cast<int8_t>(q);
        sum += q;
    }
    for (int32_t k = in_dim; k < in_pad; ++k) dst[k] = 0;
    x_sum_out = sum;
    return amax / 127.0f;
}

// ============================================================================
// 4. BitLinear I2 2-bit Packed Layer (Shared by Trainer Export & Engine)
// ============================================================================
struct BitLinear {
    bool    is_1bit = false;
    int32_t in_dim  = 0;
    int32_t in_pad  = 0;
    int32_t out_dim = 0;
    float   w_scale = 1.0f;
    AlignedVec<uint8_t> packed;
    AlignedVec<uint8_t> packed_1b;
    std::vector<float>  row_scales;

    void pack_from_ternary(const int8_t* w_row_major, int32_t in_d, int32_t out_d, float scale) {
        is_1bit = false;
        in_dim = in_d;
        in_pad = ((in_d + 127) / 128) * 128;
        out_dim = out_d;
        w_scale = scale;
        packed_1b.resize(0);
        row_scales.clear();

        size_t row_bytes = static_cast<size_t>(in_pad / 4);
        packed.resize(static_cast<size_t>(out_dim) * row_bytes, 0);

        auto gw = [&](int32_t m, int32_t k) -> uint8_t {
            int8_t w = (k < in_dim) ? w_row_major[static_cast<size_t>(m) * in_dim + k] : int8_t(0);
            return static_cast<uint8_t>(w + 1);
        };
        for (int32_t m = 0; m < out_dim; ++m) {
            uint8_t* dst = packed.ptr() + static_cast<size_t>(m) * row_bytes;
            for (int32_t g = 0; g < in_pad; g += 128) {
                uint8_t* blk = dst + g / 4;
                for (int32_t j = 0; j < 32; ++j) {
                    uint8_t w0 = gw(m, g + 0 * 32 + j);
                    uint8_t w1 = gw(m, g + 1 * 32 + j);
                    uint8_t w2 = gw(m, g + 2 * 32 + j);
                    uint8_t w3 = gw(m, g + 3 * 32 + j);
                    blk[j] = static_cast<uint8_t>(w0 | (w1 << 2) | (w2 << 4) | (w3 << 6));
                }
            }
        }
    }

    void pack_from_fp32(const float* w_fp32, int32_t in_d, int32_t out_d) {
        size_t n = static_cast<size_t>(out_d) * in_d;
        double abs_sum = 0.0;
        for (size_t i = 0; i < n; ++i) abs_sum += std::fabs(w_fp32[i]);
        float gamma = std::max(1e-6f, static_cast<float>(abs_sum / static_cast<double>(n)));
        std::vector<int8_t> trit(n);
        float inv = 1.0f / gamma;
        for (size_t i = 0; i < n; ++i) {
            int q = static_cast<int>(std::nearbyint(w_fp32[i] * inv));
            trit[i] = static_cast<int8_t>(std::max(-1, std::min(1, q)));
        }
        pack_from_ternary(trit.data(), in_d, out_d, gamma);
    }

    void pack_from_fp32_1bit(const float* w_fp32, int32_t in_d, int32_t out_d) {
        is_1bit = true;
        in_dim = in_d;
        in_pad = ((in_d + 127) / 128) * 128;
        out_dim = out_d;
        w_scale = 1.0f;
        packed.resize(0);
        size_t row_bytes = static_cast<size_t>(in_pad / 8);
        packed_1b.resize(static_cast<size_t>(out_dim) * row_bytes, 0);
        row_scales.resize(static_cast<size_t>(out_dim), 1e-6f);
        for (int32_t m = 0; m < out_dim; ++m) {
            const float* wr = w_fp32 + static_cast<size_t>(m) * in_dim;
            double abs_sum = 0.0;
            for (int32_t k = 0; k < in_dim; ++k) abs_sum += std::fabs(wr[k]);
            row_scales[m] = std::max(1e-6f, static_cast<float>(abs_sum / static_cast<double>(in_dim)));
            uint8_t* dst = packed_1b.ptr() + static_cast<size_t>(m) * row_bytes;
            for (int32_t k = 0; k < in_dim; ++k) {
                if (wr[k] >= 0.0f) dst[k >> 3] |= static_cast<uint8_t>(1u << (k & 7));
            }
        }
    }

    size_t memory_bytes() const { return is_1bit ? (packed_1b.bytes() + row_scales.size() * sizeof(float)) : packed.bytes(); }

    void write_bin_1b(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&in_dim), sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(&out_dim), sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(row_scales.data()),
                 static_cast<std::streamsize>(row_scales.size() * sizeof(float)));
        uint64_t sz = packed_1b.bytes();
        os.write(reinterpret_cast<const char*>(&sz), sizeof(uint64_t));
        if (sz > 0) os.write(reinterpret_cast<const char*>(packed_1b.ptr()), static_cast<std::streamsize>(sz));
    }

    bool read_bin_1b(std::istream& is) {
        is_1bit = true;
        packed.resize(0);
        if (!is.read(reinterpret_cast<char*>(&in_dim), sizeof(int32_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&out_dim), sizeof(int32_t))) return false;
        if (in_dim <= 0 || out_dim <= 0) return false;
        row_scales.resize(static_cast<size_t>(out_dim));
        if (!is.read(reinterpret_cast<char*>(row_scales.data()),
                     static_cast<std::streamsize>(row_scales.size() * sizeof(float)))) return false;
        uint64_t sz = 0;
        if (!is.read(reinterpret_cast<char*>(&sz), sizeof(uint64_t))) return false;
        in_pad = ((in_dim + 127) / 128) * 128;
        if (sz != static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(in_pad / 8)) return false;
        packed_1b.resize(static_cast<size_t>(sz), 0);
        return static_cast<bool>(is.read(reinterpret_cast<char*>(packed_1b.ptr()), static_cast<std::streamsize>(sz)));
    }

    void write_bin(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&in_dim), sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(&out_dim), sizeof(int32_t));
        os.write(reinterpret_cast<const char*>(&w_scale), sizeof(float));
        uint64_t sz = packed.bytes();
        os.write(reinterpret_cast<const char*>(&sz), sizeof(uint64_t));
        if (sz > 0) os.write(reinterpret_cast<const char*>(packed.ptr()), static_cast<std::streamsize>(sz));
    }

    bool read_bin(std::istream& is) {
        if (!is.read(reinterpret_cast<char*>(&in_dim), sizeof(int32_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&out_dim), sizeof(int32_t))) return false;
        if (!is.read(reinterpret_cast<char*>(&w_scale), sizeof(float))) return false;
        uint64_t sz = 0;
        if (!is.read(reinterpret_cast<char*>(&sz), sizeof(uint64_t))) return false;
        in_pad = ((in_dim + 127) / 128) * 128;
        if (sz != static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(in_pad / 4)) return false;
        packed.resize(static_cast<size_t>(sz), 0);
        return static_cast<bool>(is.read(reinterpret_cast<char*>(packed.ptr()), static_cast<std::streamsize>(sz)));
    }

    template <int B>
    void forward_quantized_range(const int8_t* qx_base, int32_t qx_stride,
                                 const int32_t* x_sums, const float* deq_scales,
                                 float* out_base, int32_t m0, int32_t m1) const {
        const size_t row_bytes = static_cast<size_t>(in_pad / 4);
        const int32_t n_blocks = in_pad / 128;

#if BITLOOP_HAS_AVX2
        const __m256i mask3 = _mm256_set1_epi8(0x03);
#if !BITLOOP_HAS_AVXVNNI
        const __m256i ones16 = _mm256_set1_epi16(1);
#endif
        for (int32_t m = m0; m < m1; ++m) {
            __m256i acc[B];
            for (int b = 0; b < B; ++b) acc[b] = _mm256_setzero_si256();
            const uint8_t* wptr = packed.ptr() + static_cast<size_t>(m) * row_bytes;
            for (int32_t g = 0; g < n_blocks; ++g, wptr += 32) {
                const __m256i p = _mm256_load_si256(reinterpret_cast<const __m256i*>(wptr));
                const __m256i w0 = _mm256_and_si256(p, mask3);
                const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(p, 2), mask3);
                const __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(p, 4), mask3);
                const __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(p, 6), mask3);
                const int32_t xoff = g * 128;
                for (int b = 0; b < B; ++b) {
                    const int8_t* xp = qx_base + static_cast<size_t>(b) * qx_stride + xoff;
                    const __m256i x0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 0));
                    const __m256i x1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 32));
                    const __m256i x2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 64));
                    const __m256i x3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xp + 96));
#if BITLOOP_HAS_AVXVNNI
                    acc[b] = _mm256_dpbusd_avx_epi32(acc[b], w0, x0);
                    acc[b] = _mm256_dpbusd_avx_epi32(acc[b], w1, x1);
                    acc[b] = _mm256_dpbusd_avx_epi32(acc[b], w2, x2);
                    acc[b] = _mm256_dpbusd_avx_epi32(acc[b], w3, x3);
#else
                    __m256i s = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16);
                    s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones16));
                    s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(w2, x2), ones16));
                    s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(w3, x3), ones16));
                    acc[b] = _mm256_add_epi32(acc[b], s);
#endif
                }
            }
            for (int b = 0; b < B; ++b) {
                int32_t dot = hsum_epi32(acc[b]) - x_sums[b];
                out_base[static_cast<size_t>(b) * out_dim + m] = static_cast<float>(dot) * deq_scales[b];
            }
        }
#else
        for (int32_t m = m0; m < m1; ++m) {
            int32_t acc[B] = {};
            const uint8_t* wptr = packed.ptr() + static_cast<size_t>(m) * row_bytes;
            for (int32_t g = 0; g < n_blocks; ++g, wptr += 32) {
                const int32_t xoff = g * 128;
                for (int32_t j = 0; j < 32; ++j) {
                    uint8_t p = wptr[j];
                    int32_t w0 = p & 3, w1 = (p >> 2) & 3, w2 = (p >> 4) & 3, w3 = (p >> 6) & 3;
                    for (int b = 0; b < B; ++b) {
                        const int8_t* xp = qx_base + static_cast<size_t>(b) * qx_stride + xoff;
                        acc[b] += w0 * xp[0 * 32 + j] + w1 * xp[1 * 32 + j]
                                + w2 * xp[2 * 32 + j] + w3 * xp[3 * 32 + j];
                    }
                }
            }
            for (int b = 0; b < B; ++b) {
                out_base[static_cast<size_t>(b) * out_dim + m] =
                    static_cast<float>(acc[b] - x_sums[b]) * deq_scales[b];
            }
        }
#endif
    }

    template <int B>
    void forward_quantized_1b_range(const int8_t* qx_base, int32_t qx_stride,
                                    const int32_t* x_sums, const float* x_scales,
                                    float* out_base, int32_t m0, int32_t m1) const {
        const size_t row_bytes = static_cast<size_t>(in_pad / 8);
        const int32_t n_chunks32 = in_pad / 32;
        const int32_t full_bytes = in_dim / 8;
        const int32_t rem_bits = in_dim & 7;
        // Pad positions [in_dim..in_pad) have qx=0, so their bit value cancels identically.
        (void)full_bytes; (void)rem_bits;
#if BITLOOP_HAS_AVX2
        const __m256i shuf = _mm256_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
        const __m256i bit_mask = _mm256_setr_epi8(
            1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
            1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
        const __m256i zero = _mm256_setzero_si256();
        const __m256i ones_u8 = _mm256_set1_epi8(1);
#if !BITLOOP_HAS_AVXVNNI
        const __m256i ones16 = _mm256_set1_epi16(1);
#endif
        for (int32_t m = m0; m < m1; ++m) {
            __m256i acc[B];
            for (int b = 0; b < B; ++b) acc[b] = _mm256_setzero_si256();
            const uint8_t* wptr = packed_1b.ptr() + static_cast<size_t>(m) * row_bytes;
            for (int32_t c = 0; c < n_chunks32; ++c, wptr += 4) {
                uint32_t w4 = 0;
                std::memcpy(&w4, wptr, sizeof(uint32_t));
                const __m256i rep = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int32_t>(w4)), shuf);
                const __m256i is_zero = _mm256_cmpeq_epi8(_mm256_and_si256(rep, bit_mask), zero);
                const __m256i mask01 = _mm256_andnot_si256(is_zero, ones_u8);
                const int32_t xoff = c * 32;
                for (int b = 0; b < B; ++b) {
                    const __m256i xv = _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(qx_base + static_cast<size_t>(b) * qx_stride + xoff));
#if BITLOOP_HAS_AVXVNNI
                    acc[b] = _mm256_dpbusd_avx_epi32(acc[b], mask01, xv);
#else
                    acc[b] = _mm256_add_epi32(acc[b], _mm256_madd_epi16(_mm256_maddubs_epi16(mask01, xv), ones16));
#endif
                }
            }
            const float rs = row_scales[m];
            for (int b = 0; b < B; ++b) {
                int32_t dot = 2 * hsum_epi32(acc[b]) - x_sums[b];
                out_base[static_cast<size_t>(b) * out_dim + m] = static_cast<float>(dot) * (x_scales[b] * rs);
            }
        }
#else
        (void)n_chunks32;
        for (int32_t m = m0; m < m1; ++m) {
            int32_t acc[B] = {};
            const uint8_t* wptr = packed_1b.ptr() + static_cast<size_t>(m) * row_bytes;
            for (int32_t k = 0; k < in_dim; ++k) {
                int32_t bit = (wptr[k >> 3] >> (k & 7)) & 1;
                if (bit) {
                    for (int b = 0; b < B; ++b) acc[b] += qx_base[static_cast<size_t>(b) * qx_stride + k];
                }
            }
            const float rs = row_scales[m];
            for (int b = 0; b < B; ++b) {
                int32_t dot = 2 * acc[b] - x_sums[b];
                out_base[static_cast<size_t>(b) * out_dim + m] = static_cast<float>(dot) * (x_scales[b] * rs);
            }
        }
#endif
    }

    void forward_quantized(ThreadPool& pool, const int8_t* qx, int32_t qx_stride,
                           const int32_t* x_sums, const float* x_scales,
                           int32_t B, float* out_batch) const {
        if (is_1bit) {
            for (int32_t b0 = 0; b0 < B; b0 += 4) {
                int32_t cur = std::min(int32_t(4), B - b0);
                const int8_t* qptr = qx + static_cast<size_t>(b0) * qx_stride;
                const int32_t* sptr = x_sums + b0;
                const float* scptr = x_scales + b0;
                float* optr = out_batch + static_cast<size_t>(b0) * out_dim;
                pool.run([&](int tid, int nt) {
                    int32_t m0 = (out_dim * tid) / nt;
                    int32_t m1 = (out_dim * (tid + 1)) / nt;
                    if (m0 >= m1) return;
                    if (cur == 1)      forward_quantized_1b_range<1>(qptr, qx_stride, sptr, scptr, optr, m0, m1);
                    else if (cur == 2) forward_quantized_1b_range<2>(qptr, qx_stride, sptr, scptr, optr, m0, m1);
                    else if (cur == 3) forward_quantized_1b_range<3>(qptr, qx_stride, sptr, scptr, optr, m0, m1);
                    else               forward_quantized_1b_range<4>(qptr, qx_stride, sptr, scptr, optr, m0, m1);
                });
            }
            return;
        }
        for (int32_t b0 = 0; b0 < B; b0 += 4) {
            int32_t cur = std::min(int32_t(4), B - b0);
            float deq[4];
            for (int32_t b = 0; b < cur; ++b) deq[b] = x_scales[b0 + b] * w_scale;
            const int8_t* qptr = qx + static_cast<size_t>(b0) * qx_stride;
            const int32_t* sptr = x_sums + b0;
            float* optr = out_batch + static_cast<size_t>(b0) * out_dim;

            pool.run([&](int tid, int nt) {
                int32_t m0 = (out_dim * tid) / nt;
                int32_t m1 = (out_dim * (tid + 1)) / nt;
                if (m0 >= m1) return;
                if (cur == 1)      forward_quantized_range<1>(qptr, qx_stride, sptr, deq, optr, m0, m1);
                else if (cur == 2) forward_quantized_range<2>(qptr, qx_stride, sptr, deq, optr, m0, m1);
                else if (cur == 3) forward_quantized_range<3>(qptr, qx_stride, sptr, deq, optr, m0, m1);
                else               forward_quantized_range<4>(qptr, qx_stride, sptr, deq, optr, m0, m1);
            });
        }
    }
};

// ============================================================================
// 5. Binary Dataset (.bld) Format: magic "BLD1" + uint64 count + uint16[count][88]
// ============================================================================
struct BldSample {
    uint16_t tokens[tok::SEQ_LEN] = {};
};

inline bool save_bld(const std::string& path, const std::vector<BldSample>& samples) {
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    const char magic[4] = {'B', 'L', 'D', '1'};
    uint64_t count = samples.size();
    os.write(magic, 4);
    os.write(reinterpret_cast<const char*>(&count), sizeof(uint64_t));
    if (count > 0) {
        os.write(reinterpret_cast<const char*>(samples.data()),
                 static_cast<std::streamsize>(count * sizeof(BldSample)));
    }
    return static_cast<bool>(os);
}

inline bool load_bld(const std::string& path, std::vector<BldSample>& samples) {
    std::ifstream is(path, std::ios::binary | std::ios::ate);
    if (!is) return false;
    auto file_size = is.tellg();
    is.seekg(0, std::ios::beg);
    char magic[4] = {};
    uint64_t count = 0;
    if (!is.read(magic, 4) || std::memcmp(magic, "BLD1", 4) != 0) return false;
    if (!is.read(reinterpret_cast<char*>(&count), sizeof(uint64_t))) return false;
    if (static_cast<uint64_t>(file_size) != 12ULL + count * sizeof(BldSample)) return false;
    samples.resize(static_cast<size_t>(count));
    if (count > 0) {
        is.read(reinterpret_cast<char*>(samples.data()),
                static_cast<std::streamsize>(count * sizeof(BldSample)));
    }
    return static_cast<bool>(is);
}

// ============================================================================
// 5b. Gen-3 Binary Dataset (.bld) Format: magic "BLD3" + uint64 count + uint16[count][100]
// ============================================================================
struct BldSampleV3 {
    uint16_t tokens[tok::SEQ_LEN_V3] = {};
};

inline bool save_bld_v3(const std::string& path, const std::vector<BldSampleV3>& samples) {
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    const char magic[4] = {'B', 'L', 'D', '3'};
    uint64_t count = samples.size();
    os.write(magic, 4);
    os.write(reinterpret_cast<const char*>(&count), sizeof(uint64_t));
    if (count > 0) {
        os.write(reinterpret_cast<const char*>(samples.data()),
                 static_cast<std::streamsize>(count * sizeof(BldSampleV3)));
    }
    return static_cast<bool>(os);
}

inline bool load_bld_v3(const std::string& path, std::vector<BldSampleV3>& samples) {
    std::ifstream is(path, std::ios::binary | std::ios::ate);
    if (!is) return false;
    auto file_size = is.tellg();
    is.seekg(0, std::ios::beg);
    char magic[4] = {};
    uint64_t count = 0;
    if (!is.read(magic, 4) || std::memcmp(magic, "BLD3", 4) != 0) return false;
    if (!is.read(reinterpret_cast<char*>(&count), sizeof(uint64_t))) return false;
    if (static_cast<uint64_t>(file_size) != 12ULL + count * sizeof(BldSampleV3)) return false;
    samples.resize(static_cast<size_t>(count));
    if (count > 0) {
        is.read(reinterpret_cast<char*>(samples.data()),
                static_cast<std::streamsize>(count * sizeof(BldSampleV3)));
    }
    return static_cast<bool>(is);
}

// ============================================================================
// 5c. Gen-5 Binary Dataset (.bld) Format: magic "BLD4" + uint64 count + BldSampleV4[count]
// ============================================================================
static constexpr uint8_t SQF_ATK_OPP   = 1u << 0;
static constexpr uint8_t SQF_DEF_ME    = 1u << 1;
static constexpr uint8_t SQF_UNDEF_ATK = 1u << 2; // friendly non-king attacked with def_cnt == 0
static constexpr uint8_t SQF_PIN       = 1u << 3;
static constexpr uint8_t SQF_SEE_SHIFT = 4;
static constexpr uint8_t SQF_SEE_MASK  = 0x03u; // 0: losing, 1: even/empty, 2: winning
static constexpr uint8_t SQF_OCCUPIED  = 1u << 6;
static constexpr int32_t MAX_PAIRS_V4  = 4;

// sq_feat[sq]: bits 0..2=atk_cnt(0..4), bits 3..5=def_cnt(0..4), bit 6=pin(0/1), bit 7=undef_atk(0/1)
struct BldSampleV4 {
    uint16_t tokens[tok::SEQ_LEN_V5] = {};
    uint8_t  sq_feat[64] = {};
    uint8_t  sq_safety[64] = {};
    uint8_t  n_pairs = 0;
    uint8_t  is_refute = 0; // 1 = <D>bad <R>rw <C1..3> <L> <D>m* <R>rb <C0> <H> <M>m* <EOS>
    uint16_t pair_good[MAX_PAIRS_V4] = {};
    uint16_t pair_bad[MAX_PAIRS_V4] = {};
};
static_assert(sizeof(BldSampleV4) == 370, "BldSampleV4 must stay compact 370 bytes");

inline bool save_bld_v4(const std::string& path, const std::vector<BldSampleV4>& samples) {
    std::ofstream os(path, std::ios::binary);
    if (!os) return false;
    const char magic[4] = {'B', 'L', 'D', '4'};
    uint64_t count = samples.size();
    os.write(magic, 4);
    os.write(reinterpret_cast<const char*>(&count), sizeof(uint64_t));
    if (count > 0) {
        os.write(reinterpret_cast<const char*>(samples.data()),
                 static_cast<std::streamsize>(count * sizeof(BldSampleV4)));
    }
    return static_cast<bool>(os);
}

inline bool load_bld_v4(const std::string& path, std::vector<BldSampleV4>& samples) {
    std::ifstream is(path, std::ios::binary | std::ios::ate);
    if (!is) return false;
    auto file_size = is.tellg();
    is.seekg(0, std::ios::beg);
    char magic[4] = {};
    uint64_t count = 0;
    if (!is.read(magic, 4) || std::memcmp(magic, "BLD4", 4) != 0) return false;
    if (!is.read(reinterpret_cast<char*>(&count), sizeof(uint64_t))) return false;
    if (static_cast<uint64_t>(file_size) != 12ULL + count * sizeof(BldSampleV4)) return false;
    samples.resize(static_cast<size_t>(count));
    if (count > 0) {
        is.read(reinterpret_cast<char*>(samples.data()),
                static_cast<std::streamsize>(count * sizeof(BldSampleV4)));
    }
    return static_cast<bool>(is);
}

// ============================================================================
// 5d. Symmetry Augmentation (Color Swap & Horizontal Flip) for BldSampleV4
// ============================================================================
inline uint16_t flip_piece_tok_color(uint16_t t) {
    if (t >= tok::PIECE_BASE + 1 && t <= tok::PIECE_BASE + 6) return static_cast<uint16_t>(t + 6);
    if (t >= tok::PIECE_BASE + 7 && t <= tok::PIECE_BASE + 12) return static_cast<uint16_t>(t - 6);
    return t;
}

inline const uint16_t* move_flip_lut(bool h_flip) {
    static uint16_t lut_v[tok::VOCAB_SIZE];
    static uint16_t lut_h[tok::VOCAB_SIZE];
    static bool ready = false;
    if (!ready) {
        for (int i = 0; i < tok::VOCAB_SIZE; ++i) {
            lut_v[i] = static_cast<uint16_t>(i);
            lut_h[i] = static_cast<uint16_t>(i);
        }
        const auto& mv = tok::move_vocab();
        for (uint16_t id = tok::MOVE_BASE; id < tok::MOVE_BASE + tok::MOVE_COUNT; ++id) {
            std::string u = mv.decode(id);
            if (u.size() < 4) continue;
            std::string uv = u, uh = u;
            uv[1] = char('8' - (u[1] - '1'));
            uv[3] = char('8' - (u[3] - '1'));
            uh[0] = char('h' - (u[0] - 'a'));
            uh[2] = char('h' - (u[2] - 'a'));
            uint16_t iv = mv.encode(uv);
            uint16_t ih = mv.encode(uh);
            if (iv != tok::UNK) lut_v[id] = iv;
            if (ih != tok::UNK) lut_h[id] = ih;
        }
        ready = true;
    }
    return h_flip ? lut_h : lut_v;
}

inline bool can_hflip_tokens_v5(const uint16_t* t) {
    return t[tok::CASTLE_IDX_V5 + 0] == tok::CK_0 && t[tok::CASTLE_IDX_V5 + 1] == tok::CQ_0 &&
           t[tok::CASTLE_IDX_V5 + 2] == tok::ck_0 && t[tok::CASTLE_IDX_V5 + 3] == tok::cq_0;
}

inline bool augment_bld_v4(const BldSampleV4& src, bool color_swap, bool h_flip, BldSampleV4& dst) {
    if (h_flip && !can_hflip_tokens_v5(src.tokens)) h_flip = false;
    if (!color_swap && !h_flip) {
        dst = src;
        return false;
    }
    const uint16_t* lv = color_swap ? move_flip_lut(false) : nullptr;
    const uint16_t* lh = h_flip ? move_flip_lut(true) : nullptr;
    auto map_move = [&](uint16_t id) -> uint16_t {
        if (lv) id = lv[id];
        if (lh) id = lh[id];
        return id;
    };
    auto map_sq = [&](int s) -> int {
        if (color_swap) s ^= 56;
        if (h_flip) s ^= 7;
        return s;
    };

    dst = src;
    for (int s = 0; s < 64; ++s) {
        int ns = map_sq(s);
        dst.tokens[tok::BOARD_OFF_V5 + ns] = color_swap ? flip_piece_tok_color(src.tokens[tok::BOARD_OFF_V5 + s])
                                                        : src.tokens[tok::BOARD_OFF_V5 + s];
        dst.sq_feat[ns] = src.sq_feat[s];
        dst.sq_safety[ns] = src.sq_safety[s];
    }
    if (color_swap) {
        dst.tokens[tok::TURN_IDX_V5] = (src.tokens[tok::TURN_IDX_V5] == tok::W_TURN) ? tok::B_TURN : tok::W_TURN;
        dst.tokens[tok::CASTLE_IDX_V5 + 0] = (src.tokens[tok::CASTLE_IDX_V5 + 2] == tok::ck_1) ? tok::CK_1 : tok::CK_0;
        dst.tokens[tok::CASTLE_IDX_V5 + 1] = (src.tokens[tok::CASTLE_IDX_V5 + 3] == tok::cq_1) ? tok::CQ_1 : tok::CQ_0;
        dst.tokens[tok::CASTLE_IDX_V5 + 2] = (src.tokens[tok::CASTLE_IDX_V5 + 0] == tok::CK_1) ? tok::ck_1 : tok::ck_0;
        dst.tokens[tok::CASTLE_IDX_V5 + 3] = (src.tokens[tok::CASTLE_IDX_V5 + 1] == tok::CQ_1) ? tok::cq_1 : tok::cq_0;
    }
    if (h_flip && src.tokens[tok::EP_IDX_V5] >= tok::EP_BASE && src.tokens[tok::EP_IDX_V5] < tok::NO_EP) {
        int f = int(src.tokens[tok::EP_IDX_V5]) - int(tok::EP_BASE);
        dst.tokens[tok::EP_IDX_V5] = static_cast<uint16_t>(tok::EP_BASE + (7 - f));
    }
    for (int i = 0; i < tok::LAST12_LEN_V5; ++i) {
        dst.tokens[tok::LAST12_OFF_V5 + i] = map_move(src.tokens[tok::LAST12_OFF_V5 + i]);
    }
    for (int i = tok::OUT_START_V5; i < tok::OUT_END_V5; ++i) {
        dst.tokens[i] = map_move(src.tokens[i]);
    }
    for (int k = 0; k < dst.n_pairs && k < MAX_PAIRS_V4; ++k) {
        dst.pair_good[k] = map_move(src.pair_good[k]);
        dst.pair_bad[k] = map_move(src.pair_bad[k]);
    }
    return h_flip;
}

inline void write_f32_vec(std::ostream& os, const std::vector<float>& v) {
    uint64_t n = v.size();
    os.write(reinterpret_cast<const char*>(&n), sizeof(uint64_t));
    if (n > 0) os.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
}

inline bool read_f32_vec(std::istream& is, std::vector<float>& v) {
    uint64_t n = 0;
    if (!is.read(reinterpret_cast<char*>(&n), sizeof(uint64_t))) return false;
    v.resize(static_cast<size_t>(n));
    return n == 0 || static_cast<bool>(is.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float))));
}

inline const char* simd_backend_name() {
#if BITLOOP_HAS_AVXVNNI
    return "AVX-VNNI (I2 vpdpbusd)";
#elif BITLOOP_HAS_AVX2
    return "AVX2 (I2 maddubs)";
#else
    return "Scalar (I2)";
#endif
}

} // namespace bitloop
