#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0

REPO="NoSleep-Tri/bitloop-chess"
TAG="data-gen5"

# Self-Play RL v4: NO .bld / PGN dataset. Defaults to --init-gen5 (chess_master_gen5_1bit.bl15t).
INIT_ARGS=()
if [[ -n "${RESUME_CKPT:-}" ]]; then
    if [[ ! -f "$RESUME_CKPT" ]]; then
        echo "ERROR: RESUME_CKPT not found: $RESUME_CKPT" >&2
        exit 1
    fi
    INIT_ARGS+=(--resume "$RESUME_CKPT")
elif [[ "${FROM_SCRATCH:-0}" == "1" ]]; then
    INIT_ARGS+=(--from-scratch)
elif [[ "${USE_GEN4:-0}" == "1" ]]; then
    if [[ ! -f "chess_master_gen4_1bit.bl15t" ]]; then
        echo "=== Downloading chess_master_gen4_1bit.bl15t from GitHub Release $TAG ==="
        if ! curl -fSL -o "chess_master_gen4_1bit.bl15t.part" "https://github.com/$REPO/releases/download/$TAG/chess_master_gen4_1bit.bl15t"; then
            rm -f "chess_master_gen4_1bit.bl15t.part"
            if command -v gh >/dev/null 2>&1 && [[ -n "${GH_TOKEN:-}" ]]; then
                gh release download "$TAG" -R "$REPO" -p "chess_master_gen4_1bit.bl15t"
            else
                echo "ERROR: failed to download chess_master_gen4_1bit.bl15t" >&2
                exit 1
            fi
        else
            mv "chess_master_gen4_1bit.bl15t.part" "chess_master_gen4_1bit.bl15t"
        fi
    fi
    INIT_ARGS+=(--init-gen4 chess_master_gen4_1bit.bl15t)
else
    GEN5_CKPT="${INIT_GEN5_CKPT:-chess_master_gen5_1bit.bl15t}"
    if [[ ! -f "$GEN5_CKPT" ]]; then
        echo "ERROR: Gen-5 BLT5 checkpoint not found: $GEN5_CKPT (attach tribu1/bitloop-chess-gen5-t4 or set INIT_GEN5_CKPT/RESUME_CKPT)" >&2
        exit 1
    fi
    INIT_ARGS+=(--init-gen5 "$GEN5_CKPT")
fi

SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:].' || true)
[[ "$SM" =~ ^[0-9]{2,3}$ ]] || SM=75
ARCH="sm_${SM}"

echo "=== [1/3] Compiling bitloop_train_cuda Gen-5 RL ($ARCH) ==="
nvcc -O3 -std=c++17 \
    -arch="$ARCH" \
    -Xcompiler -Wall,-Wextra \
    bitloop_train_cuda.cu -lcublas -o bitloop_train_cuda

echo "=== [2/3] Running CUDA grad-check (incl. RL val_head & soft_policy+KL) ==="
./bitloop_train_cuda --grad-check --label-smooth 0.05

PROMOTE_ARGS=()
if [[ -n "${RL_PROMOTE_PCT:-}" ]]; then
    PROMOTE_ARGS+=(--rl-promote-pct "$RL_PROMOTE_PCT")
fi

echo "=== [3/3] Running Pure Self-Play RL v4 (0 PGN / 0 .bld, 1-bit BL20) ==="
./bitloop_train_cuda --rl \
    "${INIT_ARGS[@]}" \
    --rl-iters "${RL_ITERS:-16}" \
    --rl-envs 64 \
    --rl-games 128 \
    --rl-sims 24 \
    --rl-max-plies 140 \
    --rl-tau-plies "${RL_TAU_PLIES:-10}" \
    --rl-adjudicate 8 \
    --rl-updates "${RL_UPDATES:-150}" \
    --rl-replay 100000 \
    --rl-window-iters "${RL_WINDOW_ITERS:-4}" \
    --val-warmup-iters "${VAL_WARMUP_ITERS:-2}" \
    --rl-arena "${RL_ARENA:-60}" \
    "${PROMOTE_ARGS[@]}" \
    --batch 64 \
    --lr 1e-4 \
    --min-lr 2e-5 \
    --ema 0.995 \
    --kl-beta "${KL_BETA:-0.05}" \
    --val-weight 0.50 \
    --feat-drop 0.40 \
    --sq-safety-weight 0.20 \
    --pair-rank-weight 0.25 \
    --halt-weight 0.20 \
    --fp16 \
    --best-out best_chess_gen5_rl_v4.bl20 \
    --best-ckpt best_master_gen5_rl_v4.bl15t \
    --ckpt chess_master_gen5_rl_v4.bl15t
