#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0

REPO="NoSleep-Tri/bitloop-chess"
TAG="data-s5400"

for f in chess_train.bld chess_val.bld chess_master_gen2_ep1.bl15t; do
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

echo "=== [1/3] Compiling bitloop_train_cuda (sm_75 T4 + sm_60 P100) ==="
nvcc -O3 -std=c++17 \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_60,code=sm_60 \
    -Xcompiler -Wall,-Wextra \
    bitloop_train_cuda.cu -lcublas -o bitloop_train_cuda

echo "=== [2/3] Running CUDA grad-check (must PASS 18/18) ==="
./bitloop_train_cuda --grad-check --label-smooth 0.05 --tactical-boost 1.5

echo "=== [3/3] Training 5 Epochs on GPU from chess_master_gen2_ep1.bl15t ==="
./bitloop_train_cuda chess_train.bld final_chess_gen2_t4.bl15 \
    --val chess_val.bld \
    --resume chess_master_gen2_ep1.bl15t \
    --epochs 5 \
    --batch 128 \
    --lr 8e-4 \
    --min-lr 5e-5 \
    --warmup 100 \
    --ema 0.997 \
    --cand-drop 0.5 \
    --label-smooth 0.05 \
    --tactical-boost 1.5 \
    --eval-every 1000 \
    --eval-samples 400 \
    --ar-samples 300 \
    --best-out best_chess_gen2_t4.bl15 \
    --ckpt chess_master_gen2_t4.bl15t
