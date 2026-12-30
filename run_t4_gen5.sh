#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0

REPO="NoSleep-Tri/bitloop-chess"
TAG="data-gen5"

for f in chess_train_v4.bld chess_val_v4.bld chess_master_gen4_1bit.bl15t; do
    if [[ ! -f "$f" ]]; then
        echo "=== Downloading $f from GitHub Release $TAG ==="
        if ! curl -fSL -o "$f.part" "https://github.com/$REPO/releases/download/$TAG/$f"; then
            rm -f "$f.part"
            if command -v gh >/dev/null 2>&1 && [[ -n "${GH_TOKEN:-}" ]]; then
                gh release download "$TAG" -R "$REPO" -p "$f"
            else
                echo "ERROR: failed to download '$f' from $REPO ($TAG). If repo is private, export GH_TOKEN or make it public." >&2
                exit 1
            fi
        else
            mv "$f.part" "$f"
        fi
    fi
done

SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:].' || true)
[[ "$SM" =~ ^[0-9]{2,3}$ ]] || SM=75
ARCH="sm_${SM}"

echo "=== [1/3] Compiling bitloop_train_cuda Gen-5 ($ARCH) ==="
nvcc -O3 -std=c++17 \
    -arch="$ARCH" \
    -Xcompiler -Wall,-Wextra \
    bitloop_train_cuda.cu -lcublas -o bitloop_train_cuda

echo "=== [2/3] Running CUDA grad-check (incl. sq_head, halt_bce, pair_rank, atk/undef emb) ==="
./bitloop_train_cuda --grad-check --label-smooth 0.05

# From-scratch fallback: drop --init-gen4 and use --steps 20000 --lr 8e-4 --min-lr 5e-5 --warmup 500.
echo "=== [3/3] Training Gen-5 1-bit BL19 via Gen-4 BLT4 surgery (10,000 steps) ==="
./bitloop_train_cuda chess_train_v4.bld final_chess_gen5_1bit.bl19 \
    --val chess_val_v4.bld \
    --init-gen4 chess_master_gen4_1bit.bl15t \
    --steps 10000 \
    --batch 64 \
    --lr 3e-4 \
    --min-lr 2e-5 \
    --warmup 300 \
    --ema 0.997 \
    --feat-drop 0.40 \
    --label-smooth 0.05 \
    --sq-safety-weight 0.20 \
    --pair-rank-weight 0.25 \
    --halt-weight 0.20 \
    --sq-posw-undef 6.0 \
    --sq-posw-pin 15.0 \
    --sq-see-w-lose 6.0 \
    --sq-see-w-win 6.0 \
    --eval-every 1000 \
    --eval-samples 400 \
    --ar-samples 300 \
    --fp16 \
    --best-out best_chess_gen5_1bit.bl19 \
    --ckpt chess_master_gen5_1bit.bl15t
