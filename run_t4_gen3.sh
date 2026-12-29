#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0

REPO="NoSleep-Tri/bitloop-chess"
TAG="${GEN3_TAG:-data-gen3}"

for f in chess_train_v3.bld chess_val_v3.bld; do
    if [[ ! -f "$f" ]]; then
        echo "=== Downloading $f from GitHub Release $TAG ==="
        if ! curl -fSL -o "$f.part" "https://github.com/$REPO/releases/download/$TAG/$f"; then
            rm -f "$f.part"
            if command -v gh >/dev/null 2>&1 && [[ -n "${GH_TOKEN:-}" ]]; then
                gh release download "$TAG" -R "$REPO" -p "$f"
            else
                echo "ERROR: failed to download '$f' from $REPO ($TAG). Upload chess_train_v3.bld & chess_val_v3.bld to release '$TAG' (or place them in cwd)." >&2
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

echo "=== [1/3] Compiling bitloop_train_cuda Gen-3 ($ARCH) ==="
nvcc -O3 -std=c++17 \
    -arch="$ARCH" \
    -Xcompiler -Wall,-Wextra \
    bitloop_train_cuda.cu -lcublas -o bitloop_train_cuda

echo "=== [2/3] Running CUDA grad-check (19/19 incl. rel_bias + 1-bit STE check) ==="
./bitloop_train_cuda --grad-check --label-smooth 0.05 --tactical-boost 1.5

echo "=== [3/3] Training Gen-3 1-bit BL18 (d=512, ff=1408, H=16/2, 15000 steps) ==="
./bitloop_train_cuda chess_train_v3.bld final_chess_gen3_1bit.bl18 \
    --val chess_val_v3.bld \
    --steps 15000 \
    --batch 64 \
    --lr 5e-4 \
    --min-lr 3e-5 \
    --warmup 200 \
    --ema 0.997 \
    --cand-drop 0.5 \
    --label-smooth 0.05 \
    --tactical-boost 1.5 \
    --eval-every 1000 \
    --eval-samples 400 \
    --ar-samples 300 \
    --fp16 \
    --best-out best_chess_gen3_1bit.bl18 \
    --ckpt chess_master_gen3_1bit.bl15t
