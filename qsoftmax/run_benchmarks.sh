#!/bin/bash

# run_benchmarks.sh
# QSoftmax Full Benchmark Suite

set -e

echo "╔══════════════════════════════════════════════════════════════════════╗"
echo "║          QSOFTMAX: Quantum-Inspired Softmax Benchmark                ║"
echo "╚══════════════════════════════════════════════════════════════════════╝"
echo ""

# Detect environment
if [ -f /.dockerenv ]; then
    ENV="Docker"
else
    ENV="Local"
fi

echo "Environment: $ENV"
echo "Architecture: $(uname -m)"
echo ""

# Create output directories
mkdir -p benchmark_results llama2_results

# ============================================================================
# C/NEON BENCHMARK
# ============================================================================

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  PHASE 1: C/NEON Benchmark"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Build if needed
if [ ! -f qsoftmax_bench ]; then
    echo "Building C benchmark..."
    if [ "$(uname)" == "Darwin" ]; then
        gcc -O3 -ffast-math -o qsoftmax_bench benchmark_c.c -lm 2>/dev/null || \
        gcc -O3 -o qsoftmax_bench benchmark_c.c -lm
    else
        gcc -O3 -mcpu=neoverse-n1 -ffast-math -fopenmp -o qsoftmax_bench benchmark_c.c -lm -fopenmp 2>/dev/null || \
        gcc -O3 -ffast-math -o qsoftmax_bench benchmark_c.c -lm
    fi
    echo "Build complete."
fi

./qsoftmax_bench

echo ""

# ============================================================================
# PYTHON BENCHMARK WITH GRAPHS
# ============================================================================

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  PHASE 2: Python Benchmark (with graph generation)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

if command -v python3 &> /dev/null; then
    python3 benchmark.py --output-dir benchmark_results --seq-lengths 64 128 256 512 1024 2048
else
    echo "Warning: Python3 not found. Skipping."
fi

echo ""

# ============================================================================
# LLAMA-2 BENCHMARK
# ============================================================================

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  PHASE 3: Llama-2-7B Style Benchmark (INT4 Quantized)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

if command -v python3 &> /dev/null; then
    python3 llama2_benchmark.py --output-dir llama2_results --int4 --seq-lengths 128 256 512 1024 2048
else
    echo "Warning: Python3 not found. Skipping."
fi

echo ""

# ============================================================================
# SUMMARY
# ============================================================================

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  BENCHMARK COMPLETE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Results saved to:"
echo "  benchmark_results/  - General benchmarks and graphs"
echo "  llama2_results/     - Llama-2 specific benchmarks and graphs"
echo ""
echo "Generated graphs:"
if [ -d benchmark_results ]; then
    ls -la benchmark_results/*.png 2>/dev/null || echo "  (no graphs generated)"
fi
echo ""
