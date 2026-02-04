# Makefile for QSoftmax
# Quantum-Inspired Softmax for ARM NEON

CC = gcc
CFLAGS = -O3 -ffast-math -fopenmp
LDFLAGS = -lm -fopenmp

# Platform-specific flags
CFLAGS_APPLE = -O3 -ffast-math
LDFLAGS_APPLE = -lm

CFLAGS_NEOVERSE = -O3 -mcpu=neoverse-n1 -ffast-math -fopenmp
LDFLAGS_NEOVERSE = -lm -fopenmp

# Sources
SRCS = benchmark_c.c
HEADERS = qsoftmax_types.h qsoftmax_neon.h

# Targets
.PHONY: all clean test apple neoverse python-test llama-test graphs

all: qsoftmax_bench

qsoftmax_bench: $(SRCS) $(HEADERS)
	$(CC) $(CFLAGS) -o $@ $(SRCS) $(LDFLAGS) 2>/dev/null || \
	$(CC) -O3 -ffast-math -o $@ $(SRCS) -lm

apple: $(SRCS) $(HEADERS)
	$(CC) $(CFLAGS_APPLE) -o qsoftmax_bench_apple $(SRCS) $(LDFLAGS_APPLE)

neoverse: $(SRCS) $(HEADERS)
	$(CC) $(CFLAGS_NEOVERSE) -o qsoftmax_bench_neoverse $(SRCS) $(LDFLAGS_NEOVERSE)

# Run benchmarks
test: qsoftmax_bench
	./qsoftmax_bench

python-test:
	python3 qsoftmax.py

benchmark: qsoftmax_bench
	./qsoftmax_bench
	python3 benchmark.py --output-dir benchmark_results

llama-test:
	python3 llama2_benchmark.py --output-dir llama2_results --int4

graphs:
	python3 benchmark.py --output-dir benchmark_results
	python3 llama2_benchmark.py --output-dir llama2_results --int4
	@echo "Graphs saved to benchmark_results/ and llama2_results/"

# Full benchmark suite
full: qsoftmax_bench
	@echo "=== C/NEON Benchmark ==="
	./qsoftmax_bench
	@echo ""
	@echo "=== Python Benchmark ==="
	python3 benchmark.py --output-dir benchmark_results
	@echo ""
	@echo "=== Llama-2 Benchmark ==="
	python3 llama2_benchmark.py --output-dir llama2_results --int4

clean:
	rm -f qsoftmax_bench qsoftmax_bench_apple qsoftmax_bench_neoverse
	rm -rf benchmark_results llama2_results __pycache__

help:
	@echo "QSoftmax Build System"
	@echo ""
	@echo "Targets:"
	@echo "  all          - Build C benchmark (default)"
	@echo "  apple        - Build for Apple Silicon"
	@echo "  neoverse     - Build for ARM Neoverse"
	@echo "  test         - Run C benchmark"
	@echo "  python-test  - Run Python tests"
	@echo "  benchmark    - Run full benchmark with graphs"
	@echo "  llama-test   - Run Llama-2 benchmark"
	@echo "  graphs       - Generate all benchmark graphs"
	@echo "  full         - Run complete benchmark suite"
	@echo "  clean        - Remove built files"
