# Dockerfile for QSoftmax Benchmark
# Optimized for ARM64 (Neoverse / Apple Silicon)

FROM arm64v8/ubuntu:22.04

# Install dependencies
RUN apt-get update && apt-get install -y \
    gcc-12 \
    g++-12 \
    build-essential \
    python3 \
    python3-pip \
    python3-dev \
    libomp-dev \
    && rm -rf /var/lib/apt/lists/*

# Set gcc-12 as default
RUN update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 100 && \
    update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-12 100

# Install Python packages
RUN pip3 install --no-cache-dir \
    numpy \
    matplotlib \
    scipy

WORKDIR /app

# Copy source files
COPY qsoftmax_types.h .
COPY qsoftmax_neon.h .
COPY benchmark_c.c .
COPY qsoftmax.py .
COPY benchmark.py .
COPY llama2_benchmark.py .
COPY Makefile .

# Build C benchmark
RUN gcc -O3 -mcpu=neoverse-n1 -ffast-math -fopenmp \
    -o qsoftmax_bench benchmark_c.c -lm -fopenmp 2>/dev/null || \
    gcc -O3 -ffast-math -o qsoftmax_bench benchmark_c.c -lm

# Create output directory
RUN mkdir -p benchmark_results llama2_results

# Default: run all benchmarks
CMD echo "=== QSoftmax C/NEON Benchmark ===" && \
    ./qsoftmax_bench && \
    echo "" && \
    echo "=== QSoftmax Python Benchmark ===" && \
    python3 benchmark.py --output-dir benchmark_results && \
    echo "" && \
    echo "=== QSoftmax Llama-2 Benchmark ===" && \
    python3 llama2_benchmark.py --output-dir llama2_results --int4 && \
    echo "" && \
    echo "Results saved to benchmark_results/ and llama2_results/"
