#!/bin/bash
# K1 acceptance run: hardware card, RV64GC baseline, RVV/OpenBLAS GEMM sweep,
# vector microbenchmarks and (if a model blob is present) the LLM decode path.
#
# Usage (on the K1 board, from the repository root):
#     bash testing/riscv/k1/run_k1_verify.sh [outdir]
#
# Everything is logged to <outdir>/<step>.log and summarised in
# <outdir>/SUMMARY.txt, which is what the porting report cites.
set -u
cd "$(dirname "$0")/../../.." || exit 1

PY=${PY:-$HOME/venv/bin/python}
OUT=${1:-$HOME/k1_verify_$(date +%Y%m%d)}
mkdir -p "$OUT"

# Staged libraries (no sudo on the board): OpenBLAS + its gfortran dependency
# live in ~/local/lib and are addressed through TL_RISCV_OPENBLAS.
export LD_LIBRARY_PATH="$HOME/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TL_RISCV_OPENBLAS="$HOME/local/lib/libopenblas.so.0"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TL_RISCV_NO_BIND=${TL_RISCV_NO_BIND:-0}

echo "== K1 verify -> $OUT"
"$PY" testing/riscv/k1/k1_caps.py 2>&1 | tee "$OUT/caps.log"

echo "-- step1 (RV64GC baseline)" | tee -a "$OUT/SUMMARY.txt"
OMP_NUM_THREADS=1 "$PY" testing/riscv/k1/test_k1_step1.py 2>&1 | tee "$OUT/step1.log"

echo "-- T.gemm sweep" | tee -a "$OUT/SUMMARY.txt"
for t in 1 2 4 8; do
  OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t \
    "$PY" testing/riscv/k1/test_k1_gemm.py 512 2>&1 | tee "$OUT/gemm_t$t.log" \
    | grep -E "^(scalar|rvv|openblas|==)"
done

echo "-- vector FMA scaling (C microbench, no tilelang)" | tee -a "$OUT/SUMMARY.txt"
gcc -O3 -fopenmp -march=rv64gcv testing/riscv/gemm/fma_scale.c -o "$OUT/fma_scale" || true
for t in 1 2 4 8; do
  OMP_NUM_THREADS=$t "$OUT/fma_scale" 2>&1 | sed "s/^/t=$t /" | tee -a "$OUT/fma_scale.log"
done

echo "-- streaming read bandwidth" | tee -a "$OUT/SUMMARY.txt"
gcc -O3 -fopenmp -march=rv64gcv testing/riscv/ime/bench_stream_bandwidth.c -o "$OUT/bw" || true
for t in 4 7 8; do
  OMP_NUM_THREADS=$t "$OUT/bw" 2>&1 | sed "s/^/t=$t /" | tee -a "$OUT/bw.log"
done

echo "-- cblas (OpenBLAS) pool check" | tee -a "$OUT/SUMMARY.txt"
gcc -O2 testing/riscv/gemm/cblas_bench.c -o "$OUT/cblas_bench" -fopenmp \
    "$TL_RISCV_OPENBLAS" -Wl,-rpath,"$HOME/local/lib" 2>/dev/null || true
if [ -x "$OUT/cblas_bench" ]; then
  for t in 4 8; do
    OPENBLAS_NUM_THREADS=$t "$OUT/cblas_bench" 2>&1 | sed "s/^/t=$t /" | tee -a "$OUT/cblas.log"
  done
fi

echo "-- LLM decode" | tee -a "$OUT/SUMMARY.txt"
BLOB=${BLOB:-$HOME/models/qwen3-0.6b-q8.bin}
TOK=${TOK:-$HOME/models/tokenizer.json}
if [ -f "$BLOB" ] && [ -f "$TOK" ]; then
  for t in 7 8; do
    OMP_NUM_THREADS=$t "$PY" tools/riscv_llm/run_model.py "$BLOB" "$TOK" \
      --prompt "The capital of France is" --n 64 --raw 2>&1 \
      | tee "$OUT/llm_t$t.log" | grep -E "model |prompt tokens|output|prefill|tok/s"
  done
else
  echo "   skipped (missing $BLOB or $TOK)" | tee -a "$OUT/SUMMARY.txt"
fi

echo "== done; logs in $OUT"
