#!/usr/bin/env bash
set -euo pipefail

NDK="${ANDROID_NDK_HOME:-$HOME/Library/Android/sdk/ndk/28.2.13676358}"
CXX="$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android28-clang++"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENG="$ROOT/ideogram/src/main/cpp/engine"
INC="$ROOT/ideogram/src/main/cpp/include"
OUT="$ROOT/cli/build_android/ideogram_cli"

mkdir -p "$(dirname "$OUT")"

"$CXX" -O3 -std=c++17 -march=armv8.2-a+fp16 -fexceptions -static-libstdc++ \
    -I"$INC" -I"$INC/QNN" -I"$ENG" \
    "$ROOT/cli/ideogram_cli.cpp" \
    "$ENG/cl_loader.cpp" \
    "$ENG/vk_loader.cpp" \
    "$ENG/ring_streamer.cpp" \
    "$ENG/qwen2_tokenizer.cpp" \
    "$ENG/cpu_dit_engine.cpp" \
    "$ENG/cl_dit_engine.cpp" \
    "$ENG/vk_dit_engine.cpp" \
    "$ENG/qnn_htp_engine.cpp" \
    "$ENG/tri_hybrid_engine.cpp" \
    "$ENG/qwen3vl_te.cpp" \
    "$ENG/flux2_vae.cpp" \
    "$ENG/gemm_bench.cpp" \
    "$ENG/ideogram_pipeline.cpp" \
    -ldl -lz -pthread -o "$OUT"

echo "Built $OUT ($(du -h "$OUT" | awk '{print $1}'))"
