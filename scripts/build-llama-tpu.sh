#!/usr/bin/env bash
# Build llama.cpp with the ggml-tpu backend: llama-server and friends that run on TPU0 with no extra flags.
#
#   bash scripts/build-llama-tpu.sh [llama.cpp source] [output dir]
#
# llama.cpp source: a checkout or source tree (default: Unsloth Studio's ~/.unsloth/llama.cpp, so the result
# accepts every flag Studio passes; otherwise a fresh ggml-org/llama.cpp clone). It is copied, never modified.
# Output (default ~/.unsloth/llama.cpp-tpu) gets the usual layout: build/bin/llama-server, the ggml/llama shared
# libraries, the CPU backend variants and libggml-tpu.so, plus a top-level llama-server link. Point Unsloth Studio
# at it with LLAMA_SERVER_PATH=<output>/build/bin/llama-server (or its custom llama.cpp folder setting).
#
# Needs cmake, a C++17 compiler, Python 3 with jax (only to export XLA's default compile options) and, at run
# time, libtpu (pip install libtpu, or jax[tpu]); the backend finds it in the usual Python locations.
set -euo pipefail
SRC=$(cd "$(dirname "$0")/.." && pwd)
LSRC=${1:-$HOME/.unsloth/llama.cpp}
OUT=${2:-$HOME/.unsloth/llama.cpp-tpu}
JOBS=${JOBS:-$(nproc)}
command -v ninja >/dev/null || python3 -m pip install -q ninja

mkdir -p "$OUT"
if [ -f "$LSRC/CMakeLists.txt" ]; then
    echo "llama.cpp source: $LSRC"
    (cd "$LSRC" && tar --exclude=./build --exclude=./.git -cf - .) | tar -xf - -C "$OUT"
else
    echo "llama.cpp source: fresh clone of ggml-org/llama.cpp"
    rm -rf "$OUT" && git clone -q --depth 1 https://github.com/ggml-org/llama.cpp "$OUT"
fi
python3 "$SRC/scripts/patch-llama-cpp.py" "$OUT"

cmake -S "$OUT" -B "$OUT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
      -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON '-DCMAKE_BUILD_RPATH=$ORIGIN' > "$OUT/cmake.log"
cmake --build "$OUT/build" -j "$JOBS" > "$OUT/build.log" 2>&1 || { tail -30 "$OUT/build.log"; exit 1; }

cmake -S "$SRC" -B "$OUT/build-tpu" -G Ninja -DGGML_TPU_JAX=OFF -DLLAMA_CPP_DIR="$OUT" -DLLAMA_CPP_BUILD="$OUT/build" \
      '-DGGML_TPU_RPATH=$ORIGIN' > "$OUT/cmake-tpu.log"
cmake --build "$OUT/build-tpu" -j "$JOBS" > "$OUT/build-tpu.log" 2>&1 || { tail -30 "$OUT/build-tpu.log"; exit 1; }
cp "$OUT/build-tpu/libggml-tpu.so" "$OUT/build/bin/"
ln -sf build/bin/llama-server "$OUT/llama-server"
printf 'ggml-tpu %s\nllama.cpp source %s\nbuilt %s\n' "$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo unknown)" "$LSRC" \
    "$(date -u +%Y-%m-%dT%H:%MZ)" > "$OUT/TPU_VERSION"
echo "done: $OUT/build/bin/llama-server (libggml-tpu.so alongside)"
