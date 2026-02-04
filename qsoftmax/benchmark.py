"""
benchmark.py
QSoftmax Comprehensive Benchmark Suite

Compares QSoftmax against:
- Standard Softmax
- Linear Attention
- Sparsemax
- Sigmoid Attention

Generates benchmark graphs and detailed analysis.
"""

import numpy as np
import time
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import json

# Import QSoftmax components
from qsoftmax import (
    QSoftmax, QSoftmaxConfig,
    StandardSoftmax, LinearAttention, SparsemaxAttention, SigmoidAttention,
    analyze_attention, create_needle_test
)

# Try to import visualization libraries
try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not installed. Graphs will not be generated.")
    print("Install with: pip install matplotlib")


# ============================================================================
# BENCHMARK CONFIGURATION
# ============================================================================

@dataclass
class BenchmarkConfig:
    """Configuration for benchmark suite"""
    seq_lengths: List[int] = None
    head_dim: int = 128
    num_iterations: int = 50
    warmup_iterations: int = 5
    output_dir: str = "benchmark_results"
    generate_graphs: bool = True

    def __post_init__(self):
        if self.seq_lengths is None:
            self.seq_lengths = [64, 128, 256, 512, 1024]


# ============================================================================
# ATTENTION METHODS REGISTRY
# ============================================================================

def get_attention_methods(head_dim: int) -> Dict:
    """Get all attention methods for comparison"""
    return {
        'QSoftmax (Full)': QSoftmax(QSoftmaxConfig(mode="full")),
        'QSoftmax (Sparse)': QSoftmax(QSoftmaxConfig(mode="sparse", use_sparse=True)),
        'QSoftmax (Standard)': QSoftmax(QSoftmaxConfig(mode="standard", use_sparse=False)),
        'Softmax': StandardSoftmax(head_dim),
        'Linear Attention': LinearAttention(head_dim),
        'Sparsemax': SparsemaxAttention(head_dim),
        'Sigmoid Attention': SigmoidAttention(head_dim),
    }


# ============================================================================
# COMPLEX MATRIX OPERATIONS BENCHMARK
# ============================================================================

def benchmark_complex_matmul(sizes: List[int], iterations: int = 100) -> Dict:
    """Benchmark different complex matrix multiplication methods"""
    results = {
        'naive_4matmul': [],
        'numpy_complex': [],
        'karatsuba_3matmul': [],
    }

    for n in sizes:
        print(f"  Complex matmul {n}x{n}...", end=" ", flush=True)

        # Generate complex matrices
        np.random.seed(42)
        A_real = np.random.randn(n, n).astype(np.float32)
        A_imag = np.random.randn(n, n).astype(np.float32)
        B_real = np.random.randn(n, n).astype(np.float32)
        B_imag = np.random.randn(n, n).astype(np.float32)

        A_complex = A_real + 1j * A_imag
        B_complex = B_real + 1j * B_imag

        # Method 1: Naive (4 real matmuls)
        # C = (A_r + i*A_i)(B_r + i*B_i) = (A_r*B_r - A_i*B_i) + i*(A_r*B_i + A_i*B_r)
        start = time.perf_counter()
        for _ in range(iterations):
            C_real = A_real @ B_real - A_imag @ B_imag
            C_imag = A_real @ B_imag + A_imag @ B_real
        naive_time = (time.perf_counter() - start) / iterations
        results['naive_4matmul'].append({'size': n, 'time_ms': naive_time * 1000})

        # Method 2: NumPy native complex
        start = time.perf_counter()
        for _ in range(iterations):
            C = A_complex @ B_complex
        numpy_time = (time.perf_counter() - start) / iterations
        results['numpy_complex'].append({'size': n, 'time_ms': numpy_time * 1000})

        # Method 3: Karatsuba-like (3 matmuls instead of 4)
        # P1 = A_r @ B_r
        # P2 = A_i @ B_i
        # P3 = (A_r + A_i) @ (B_r + B_i)
        # C_real = P1 - P2
        # C_imag = P3 - P1 - P2
        start = time.perf_counter()
        for _ in range(iterations):
            P1 = A_real @ B_real
            P2 = A_imag @ B_imag
            P3 = (A_real + A_imag) @ (B_real + B_imag)
            C_real = P1 - P2
            C_imag = P3 - P1 - P2
        karatsuba_time = (time.perf_counter() - start) / iterations
        results['karatsuba_3matmul'].append({'size': n, 'time_ms': karatsuba_time * 1000})

        print(f"done (naive={naive_time*1000:.2f}ms, karatsuba={karatsuba_time*1000:.2f}ms)")

    return results


# ============================================================================
# NEEDLE IN HAYSTACK BENCHMARK
# ============================================================================

def benchmark_needle_haystack(
    methods: Dict,
    seq_lengths: List[int],
    head_dim: int,
    iterations: int
) -> Dict:
    """Benchmark needle-in-haystack performance"""
    results = {name: [] for name in methods.keys()}

    for seq_len in seq_lengths:
        print(f"  Seq length {seq_len}...", end=" ", flush=True)

        Q, K, V, needle_idx = create_needle_test(seq_len, head_dim)

        for name, method in methods.items():
            # Warmup
            try:
                _, attn = method(Q, K, V)
            except Exception as e:
                print(f"\n    Warning: {name} failed at seq_len={seq_len}: {e}")
                results[name].append({
                    'seq_len': seq_len,
                    'needle_attention': 0,
                    'time_ms': float('inf'),
                    'stats': {}
                })
                continue

            # Benchmark
            start = time.perf_counter()
            for _ in range(iterations):
                output, attn = method(Q, K, V)
            elapsed = (time.perf_counter() - start) / iterations

            # Analyze
            stats = analyze_attention(attn[0], name)
            needle_attn = float(attn[0, needle_idx])

            results[name].append({
                'seq_len': seq_len,
                'needle_attention': needle_attn,
                'time_ms': elapsed * 1000,
                'stats': stats
            })

        print("done")

    return results


# ============================================================================
# SPARSITY BENCHMARK
# ============================================================================

def benchmark_sparsity(
    methods: Dict,
    seq_lengths: List[int],
    head_dim: int
) -> Dict:
    """Benchmark attention sparsity"""
    results = {name: [] for name in methods.keys()}

    for seq_len in seq_lengths:
        Q, K, V, _ = create_needle_test(seq_len, head_dim)

        for name, method in methods.items():
            try:
                _, attn = method(Q, K, V)
                stats = analyze_attention(attn[0], name)

                results[name].append({
                    'seq_len': seq_len,
                    'sparsity': stats['sparsity'],
                    'entropy': stats['entropy'],
                    'num_nonzero': stats['num_nonzero'],
                    'top_10_mass': stats.get('top_10_mass', 0)
                })
            except:
                results[name].append({
                    'seq_len': seq_len,
                    'sparsity': 0,
                    'entropy': 0,
                    'num_nonzero': seq_len,
                    'top_10_mass': 0
                })

    return results


# ============================================================================
# GRAPH GENERATION
# ============================================================================

def generate_graphs(
    needle_results: Dict,
    sparsity_results: Dict,
    complex_results: Dict,
    output_dir: str
):
    """Generate all benchmark graphs"""
    if not HAS_MATPLOTLIB:
        print("Skipping graph generation (matplotlib not available)")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Color scheme
    colors = {
        'QSoftmax (Full)': '#2ecc71',      # Green
        'QSoftmax (Sparse)': '#27ae60',    # Dark green
        'QSoftmax (Standard)': '#1abc9c',  # Teal
        'Softmax': '#e74c3c',              # Red
        'Linear Attention': '#3498db',      # Blue
        'Sparsemax': '#9b59b6',            # Purple
        'Sigmoid Attention': '#f39c12',    # Orange
    }

    # =========================================================================
    # Graph 1: Needle Attention vs Sequence Length
    # =========================================================================
    plt.figure(figsize=(12, 8))

    for name, results in needle_results.items():
        if len(results) == 0:
            continue
        seq_lens = [r['seq_len'] for r in results]
        needle_attns = [r['needle_attention'] for r in results]
        color = colors.get(name, '#7f8c8d')
        linestyle = '-' if 'QSoftmax' in name else '--'
        marker = 'o' if 'QSoftmax' in name else 's'
        plt.plot(seq_lens, needle_attns, label=name, color=color,
                 linestyle=linestyle, marker=marker, markersize=8, linewidth=2)

    plt.xlabel('Sequence Length', fontsize=14)
    plt.ylabel('Needle Attention Weight', fontsize=14)
    plt.title('QSoftmax vs Alternatives: Needle-in-Haystack Test\n(Higher is Better)', fontsize=16)
    plt.legend(loc='upper right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xscale('log', base=2)
    plt.yscale('log')

    # Add annotation
    plt.annotate('Softmax dilutes as\nO(√log L) grows',
                 xy=(2048, 0.005), xytext=(512, 0.001),
                 fontsize=10, color='#e74c3c',
                 arrowprops=dict(arrowstyle='->', color='#e74c3c'))

    plt.tight_layout()
    plt.savefig(f'{output_dir}/needle_attention.png', dpi=150)
    plt.savefig(f'{output_dir}/needle_attention.pdf')
    plt.close()

    print(f"  Saved: {output_dir}/needle_attention.png")

    # =========================================================================
    # Graph 2: Attention Sparsity
    # =========================================================================
    plt.figure(figsize=(12, 8))

    for name, results in sparsity_results.items():
        if len(results) == 0:
            continue
        seq_lens = [r['seq_len'] for r in results]
        sparsity = [r['sparsity'] * 100 for r in results]
        color = colors.get(name, '#7f8c8d')
        linestyle = '-' if 'QSoftmax' in name else '--'
        plt.plot(seq_lens, sparsity, label=name, color=color,
                 linestyle=linestyle, marker='o', markersize=8, linewidth=2)

    plt.xlabel('Sequence Length', fontsize=14)
    plt.ylabel('Sparsity (%)', fontsize=14)
    plt.title('Attention Sparsity Comparison\n(Higher = More Sparse)', fontsize=16)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xscale('log', base=2)
    plt.ylim(0, 100)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/sparsity.png', dpi=150)
    plt.savefig(f'{output_dir}/sparsity.pdf')
    plt.close()

    print(f"  Saved: {output_dir}/sparsity.png")

    # =========================================================================
    # Graph 3: Entropy (Information Content)
    # =========================================================================
    plt.figure(figsize=(12, 8))

    for name, results in sparsity_results.items():
        if len(results) == 0:
            continue
        seq_lens = [r['seq_len'] for r in results]
        entropy = [r['entropy'] for r in results]
        color = colors.get(name, '#7f8c8d')
        linestyle = '-' if 'QSoftmax' in name else '--'
        plt.plot(seq_lens, entropy, label=name, color=color,
                 linestyle=linestyle, marker='o', markersize=8, linewidth=2)

    # Add theoretical maximum (log2(L))
    seq_range = np.array([64, 128, 256, 512, 1024, 2048, 4096])
    max_entropy = np.log2(seq_range)
    plt.plot(seq_range, max_entropy, 'k:', label='Max Entropy (log₂ L)', linewidth=2)

    plt.xlabel('Sequence Length', fontsize=14)
    plt.ylabel('Entropy (bits)', fontsize=14)
    plt.title('Attention Entropy Comparison\n(Lower = More Focused)', fontsize=16)
    plt.legend(loc='upper left', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xscale('log', base=2)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/entropy.png', dpi=150)
    plt.savefig(f'{output_dir}/entropy.pdf')
    plt.close()

    print(f"  Saved: {output_dir}/entropy.png")

    # =========================================================================
    # Graph 4: Inference Time
    # =========================================================================
    plt.figure(figsize=(12, 8))

    for name, results in needle_results.items():
        if len(results) == 0:
            continue
        seq_lens = [r['seq_len'] for r in results]
        times = [r['time_ms'] for r in results]
        color = colors.get(name, '#7f8c8d')
        linestyle = '-' if 'QSoftmax' in name else '--'
        plt.plot(seq_lens, times, label=name, color=color,
                 linestyle=linestyle, marker='o', markersize=8, linewidth=2)

    plt.xlabel('Sequence Length', fontsize=14)
    plt.ylabel('Time (ms)', fontsize=14)
    plt.title('Inference Time Comparison', fontsize=16)
    plt.legend(loc='upper left', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xscale('log', base=2)
    plt.yscale('log')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/inference_time.png', dpi=150)
    plt.savefig(f'{output_dir}/inference_time.pdf')
    plt.close()

    print(f"  Saved: {output_dir}/inference_time.png")

    # =========================================================================
    # Graph 5: Complex Matrix Multiplication
    # =========================================================================
    if complex_results:
        plt.figure(figsize=(12, 8))

        method_colors = {
            'naive_4matmul': '#e74c3c',
            'numpy_complex': '#3498db',
            'karatsuba_3matmul': '#2ecc71',
        }

        method_labels = {
            'naive_4matmul': 'Naive (4 matmuls)',
            'numpy_complex': 'NumPy Complex',
            'karatsuba_3matmul': 'Karatsuba (3 matmuls)',
        }

        for method_name, results in complex_results.items():
            sizes = [r['size'] for r in results]
            times = [r['time_ms'] for r in results]
            color = method_colors.get(method_name, '#7f8c8d')
            label = method_labels.get(method_name, method_name)
            plt.plot(sizes, times, label=label, color=color,
                     marker='o', markersize=8, linewidth=2)

        plt.xlabel('Matrix Size (N×N)', fontsize=14)
        plt.ylabel('Time (ms)', fontsize=14)
        plt.title('Complex Matrix Multiplication Methods\n(Lower is Better)', fontsize=16)
        plt.legend(loc='upper left', fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xscale('log', base=2)
        plt.yscale('log')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/complex_matmul.png', dpi=150)
        plt.savefig(f'{output_dir}/complex_matmul.pdf')
        plt.close()

        print(f"  Saved: {output_dir}/complex_matmul.png")

    # =========================================================================
    # Graph 6: QSoftmax Advantage Ratio
    # =========================================================================
    plt.figure(figsize=(12, 8))

    qsoftmax_results = needle_results.get('QSoftmax (Full)', [])
    softmax_results = needle_results.get('Softmax', [])

    if qsoftmax_results and softmax_results:
        seq_lens = [r['seq_len'] for r in qsoftmax_results]
        ratios = []

        for q, s in zip(qsoftmax_results, softmax_results):
            if s['needle_attention'] > 1e-10:
                ratio = q['needle_attention'] / s['needle_attention']
            else:
                ratio = float('inf')
            ratios.append(min(ratio, 1000))  # Cap for visualization

        plt.bar(range(len(seq_lens)), ratios, color='#2ecc71', edgecolor='#27ae60', linewidth=2)
        plt.xticks(range(len(seq_lens)), [str(s) for s in seq_lens])
        plt.xlabel('Sequence Length', fontsize=14)
        plt.ylabel('QSoftmax / Softmax Ratio', fontsize=14)
        plt.title('QSoftmax Advantage Over Softmax\n(Needle Attention Ratio)', fontsize=16)

        # Add ratio labels on bars
        for i, ratio in enumerate(ratios):
            plt.text(i, ratio + 0.5, f'{ratio:.1f}x', ha='center', fontsize=10, fontweight='bold')

        plt.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/qsoftmax_advantage.png', dpi=150)
        plt.savefig(f'{output_dir}/qsoftmax_advantage.pdf')
        plt.close()

        print(f"  Saved: {output_dir}/qsoftmax_advantage.png")

    # =========================================================================
    # Graph 7: Summary Dashboard
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Panel A: Needle Attention
    ax = axes[0, 0]
    for name in ['QSoftmax (Full)', 'Softmax', 'Sparsemax']:
        results = needle_results.get(name, [])
        if results:
            seq_lens = [r['seq_len'] for r in results]
            needle_attns = [r['needle_attention'] for r in results]
            ax.plot(seq_lens, needle_attns, label=name, color=colors.get(name),
                    marker='o', linewidth=2)
    ax.set_xlabel('Sequence Length')
    ax.set_ylabel('Needle Attention')
    ax.set_title('A) Needle-in-Haystack Performance')
    ax.legend()
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    # Panel B: Sparsity
    ax = axes[0, 1]
    for name in ['QSoftmax (Full)', 'Softmax', 'Sparsemax']:
        results = sparsity_results.get(name, [])
        if results:
            seq_lens = [r['seq_len'] for r in results]
            sparsity = [r['sparsity'] * 100 for r in results]
            ax.plot(seq_lens, sparsity, label=name, color=colors.get(name),
                    marker='o', linewidth=2)
    ax.set_xlabel('Sequence Length')
    ax.set_ylabel('Sparsity (%)')
    ax.set_title('B) Attention Sparsity')
    ax.legend()
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)

    # Panel C: Entropy
    ax = axes[1, 0]
    for name in ['QSoftmax (Full)', 'Softmax', 'Linear Attention']:
        results = sparsity_results.get(name, [])
        if results:
            seq_lens = [r['seq_len'] for r in results]
            entropy = [r['entropy'] for r in results]
            ax.plot(seq_lens, entropy, label=name, color=colors.get(name),
                    marker='o', linewidth=2)
    ax.set_xlabel('Sequence Length')
    ax.set_ylabel('Entropy (bits)')
    ax.set_title('C) Attention Entropy')
    ax.legend()
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)

    # Panel D: Time
    ax = axes[1, 1]
    for name in ['QSoftmax (Full)', 'Softmax', 'Linear Attention']:
        results = needle_results.get(name, [])
        if results:
            seq_lens = [r['seq_len'] for r in results]
            times = [r['time_ms'] for r in results]
            ax.plot(seq_lens, times, label=name, color=colors.get(name),
                    marker='o', linewidth=2)
    ax.set_xlabel('Sequence Length')
    ax.set_ylabel('Time (ms)')
    ax.set_title('D) Inference Time')
    ax.legend()
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)

    plt.suptitle('QSoftmax Benchmark Dashboard', fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/dashboard.png', dpi=150)
    plt.savefig(f'{output_dir}/dashboard.pdf')
    plt.close()

    print(f"  Saved: {output_dir}/dashboard.png")


# ============================================================================
# MAIN BENCHMARK RUNNER
# ============================================================================

def run_full_benchmark(config: BenchmarkConfig):
    """Run full benchmark suite"""

    print("\n" + "="*75)
    print("  QSOFTMAX COMPREHENSIVE BENCHMARK SUITE")
    print("="*75 + "\n")

    print(f"Configuration:")
    print(f"  Sequence lengths: {config.seq_lengths}")
    print(f"  Head dimension: {config.head_dim}")
    print(f"  Iterations: {config.num_iterations}")
    print(f"  Output directory: {config.output_dir}")
    print()

    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)

    # Get attention methods
    methods = get_attention_methods(config.head_dim)

    # =========================================================================
    # Benchmark 1: Needle in Haystack
    # =========================================================================
    print("-" * 75)
    print("  BENCHMARK 1: Needle-in-Haystack Test")
    print("-" * 75)

    needle_results = benchmark_needle_haystack(
        methods, config.seq_lengths, config.head_dim, config.num_iterations
    )

    # =========================================================================
    # Benchmark 2: Sparsity Analysis
    # =========================================================================
    print("\n" + "-" * 75)
    print("  BENCHMARK 2: Sparsity Analysis")
    print("-" * 75)

    sparsity_results = benchmark_sparsity(
        methods, config.seq_lengths, config.head_dim
    )

    # =========================================================================
    # Benchmark 3: Complex Matrix Multiplication
    # =========================================================================
    print("\n" + "-" * 75)
    print("  BENCHMARK 3: Complex Matrix Multiplication")
    print("-" * 75)

    complex_sizes = [64, 128, 256, 512]
    complex_results = benchmark_complex_matmul(complex_sizes, iterations=50)

    # =========================================================================
    # Generate Graphs
    # =========================================================================
    if config.generate_graphs:
        print("\n" + "-" * 75)
        print("  GENERATING GRAPHS")
        print("-" * 75)

        generate_graphs(needle_results, sparsity_results, complex_results, config.output_dir)

    # =========================================================================
    # Save Results
    # =========================================================================
    results = {
        'config': {
            'seq_lengths': config.seq_lengths,
            'head_dim': config.head_dim,
            'iterations': config.num_iterations,
        },
        'needle_haystack': needle_results,
        'sparsity': sparsity_results,
        'complex_matmul': complex_results,
    }

    with open(f'{config.output_dir}/results.json', 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n  Saved: {config.output_dir}/results.json")

    # =========================================================================
    # Print Summary
    # =========================================================================
    print("\n" + "="*75)
    print("  BENCHMARK SUMMARY")
    print("="*75 + "\n")

    # Needle attention summary
    print("Needle Attention at max sequence length ({}):\n".format(config.seq_lengths[-1]))
    print(f"  {'Method':<25} {'Needle Attn':>15} {'Time (ms)':>12}")
    print("  " + "-" * 55)

    for name, results in needle_results.items():
        if results:
            last = results[-1]
            print(f"  {name:<25} {last['needle_attention']:>15.6f} {last['time_ms']:>12.2f}")

    # QSoftmax advantage
    print("\n" + "-" * 75)
    print("QSoftmax Advantage Over Softmax:")
    print("-" * 75 + "\n")

    qsoftmax_full = needle_results.get('QSoftmax (Full)', [])
    softmax_std = needle_results.get('Softmax', [])

    if qsoftmax_full and softmax_std:
        print(f"  {'Seq Len':<10} {'QSoftmax':>12} {'Softmax':>12} {'Ratio':>10}")
        print("  " + "-" * 45)

        for q, s in zip(qsoftmax_full, softmax_std):
            ratio = q['needle_attention'] / (s['needle_attention'] + 1e-10)
            print(f"  {q['seq_len']:<10} {q['needle_attention']:>12.6f} {s['needle_attention']:>12.6f} {ratio:>10.1f}x")

    print("\n" + "="*75)
    print(f"  Results saved to: {config.output_dir}/")
    print("="*75 + "\n")


# ============================================================================
# CLI ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="QSoftmax Benchmark Suite")
    parser.add_argument('--seq-lengths', type=int, nargs='+',
                        default=[64, 128, 256, 512, 1024],
                        help='Sequence lengths to test')
    parser.add_argument('--head-dim', type=int, default=128,
                        help='Attention head dimension')
    parser.add_argument('--iterations', type=int, default=30,
                        help='Number of iterations per test')
    parser.add_argument('--output-dir', type=str, default='benchmark_results',
                        help='Output directory for results and graphs')
    parser.add_argument('--no-graphs', action='store_true',
                        help='Skip graph generation')

    args = parser.parse_args()

    config = BenchmarkConfig(
        seq_lengths=args.seq_lengths,
        head_dim=args.head_dim,
        num_iterations=args.iterations,
        output_dir=args.output_dir,
        generate_graphs=not args.no_graphs
    )

    run_full_benchmark(config)
