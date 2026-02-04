"""
qsoftmax_onnx.py
ONNX Export and Runtime for QSoftmax on ARM

Provides:
- ONNX model export for QSoftmax attention
- ONNX Runtime inference optimized for ARM (CoreML on Apple Silicon, NNAPI on Android)
- Custom ONNX operator for quantum state encoding
"""

import numpy as np
import os
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass

try:
    import onnx
    from onnx import helper, TensorProto, numpy_helper
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except ImportError:
    ORT_AVAILABLE = False


@dataclass
class QSoftmaxONNXConfig:
    """Configuration for ONNX export"""
    num_basis_states: int = 4
    interference_threshold: float = 0.1
    use_sparse: bool = True
    opset_version: int = 17
    use_fp16: bool = False  # Enable for faster ARM inference


def check_arm_platform() -> Dict[str, Any]:
    """Detect ARM platform and available optimizations"""
    import platform
    import subprocess

    info = {
        'machine': platform.machine(),
        'processor': platform.processor(),
        'is_arm': platform.machine() in ('arm64', 'aarch64', 'armv8'),
        'system': platform.system(),
        'available_providers': [],
        'recommended_provider': 'CPUExecutionProvider',
    }

    if ORT_AVAILABLE:
        info['available_providers'] = ort.get_available_providers()

        # Prioritize ARM-optimized execution providers
        if 'CoreMLExecutionProvider' in info['available_providers']:
            info['recommended_provider'] = 'CoreMLExecutionProvider'
            info['platform_note'] = 'Apple Silicon detected - using CoreML for ANE/GPU acceleration'
        elif 'ArmNNExecutionProvider' in info['available_providers']:
            info['recommended_provider'] = 'ArmNNExecutionProvider'
            info['platform_note'] = 'ARM NN detected - using optimized ARM kernels'
        elif 'ACLExecutionProvider' in info['available_providers']:
            info['recommended_provider'] = 'ACLExecutionProvider'
            info['platform_note'] = 'ARM Compute Library detected'
        elif info['is_arm']:
            info['platform_note'] = 'ARM detected - using CPU with NEON optimizations'

    return info


class QSoftmaxONNXExporter:
    """Export QSoftmax to ONNX format"""

    def __init__(self, config: Optional[QSoftmaxONNXConfig] = None):
        if not ONNX_AVAILABLE:
            raise ImportError("onnx package required. Install with: pip install onnx")
        self.config = config or QSoftmaxONNXConfig()

    def _create_encoding_subgraph(
        self,
        input_name: str,
        output_real_name: str,
        output_imag_name: str,
        seq_len: int,
        head_dim: int
    ) -> list:
        """Create ONNX nodes for quantum state encoding"""
        nodes = []
        num_basis = self.config.num_basis_states
        group_size = head_dim // num_basis

        # Reshape input for group processing: [seq_len, num_basis, group_size]
        reshape_shape = helper.make_node(
            'Constant',
            inputs=[],
            outputs=[f'{input_name}_reshape_shape'],
            value=numpy_helper.from_array(
                np.array([seq_len, num_basis, group_size], dtype=np.int64),
                name=f'{input_name}_reshape_shape_val'
            )
        )
        nodes.append(reshape_shape)

        reshape_node = helper.make_node(
            'Reshape',
            inputs=[input_name, f'{input_name}_reshape_shape'],
            outputs=[f'{input_name}_grouped']
        )
        nodes.append(reshape_node)

        # Compute magnitude: sqrt(mean(x^2))
        square_node = helper.make_node(
            'Mul',
            inputs=[f'{input_name}_grouped', f'{input_name}_grouped'],
            outputs=[f'{input_name}_squared']
        )
        nodes.append(square_node)

        mean_node = helper.make_node(
            'ReduceMean',
            inputs=[f'{input_name}_squared'],
            outputs=[f'{input_name}_mean_sq'],
            axes=[2],
            keepdims=1
        )
        nodes.append(mean_node)

        eps_const = helper.make_node(
            'Constant',
            inputs=[],
            outputs=[f'{input_name}_eps'],
            value=numpy_helper.from_array(np.array([1e-8], dtype=np.float32))
        )
        nodes.append(eps_const)

        add_eps_node = helper.make_node(
            'Add',
            inputs=[f'{input_name}_mean_sq', f'{input_name}_eps'],
            outputs=[f'{input_name}_mean_sq_eps']
        )
        nodes.append(add_eps_node)

        sqrt_node = helper.make_node(
            'Sqrt',
            inputs=[f'{input_name}_mean_sq_eps'],
            outputs=[f'{input_name}_magnitude']
        )
        nodes.append(sqrt_node)

        # Compute phase: sum(x * weights) / (energy + eps)
        # Using simplified phase computation for ONNX compatibility
        sum_node = helper.make_node(
            'ReduceSum',
            inputs=[f'{input_name}_grouped'],
            outputs=[f'{input_name}_sum'],
            axes=[2],
            keepdims=1
        )
        nodes.append(sum_node)

        energy_node = helper.make_node(
            'ReduceSum',
            inputs=[f'{input_name}_squared'],
            outputs=[f'{input_name}_energy'],
            axes=[2],
            keepdims=1
        )
        nodes.append(energy_node)

        energy_eps_node = helper.make_node(
            'Add',
            inputs=[f'{input_name}_energy', f'{input_name}_eps'],
            outputs=[f'{input_name}_energy_eps']
        )
        nodes.append(energy_eps_node)

        phase_raw_node = helper.make_node(
            'Div',
            inputs=[f'{input_name}_sum', f'{input_name}_energy_eps'],
            outputs=[f'{input_name}_phase_raw']
        )
        nodes.append(phase_raw_node)

        # Compute real and imaginary parts: magnitude * cos(phase), magnitude * sin(phase)
        cos_node = helper.make_node(
            'Cos',
            inputs=[f'{input_name}_phase_raw'],
            outputs=[f'{input_name}_cos_phase']
        )
        nodes.append(cos_node)

        sin_node = helper.make_node(
            'Sin',
            inputs=[f'{input_name}_phase_raw'],
            outputs=[f'{input_name}_sin_phase']
        )
        nodes.append(sin_node)

        real_node = helper.make_node(
            'Mul',
            inputs=[f'{input_name}_magnitude', f'{input_name}_cos_phase'],
            outputs=[f'{input_name}_real_unsq']
        )
        nodes.append(real_node)

        imag_node = helper.make_node(
            'Mul',
            inputs=[f'{input_name}_magnitude', f'{input_name}_sin_phase'],
            outputs=[f'{input_name}_imag_unsq']
        )
        nodes.append(imag_node)

        # Squeeze to [seq_len, num_basis]
        squeeze_real = helper.make_node(
            'Squeeze',
            inputs=[f'{input_name}_real_unsq'],
            outputs=[output_real_name],
            axes=[2]
        )
        nodes.append(squeeze_real)

        squeeze_imag = helper.make_node(
            'Squeeze',
            inputs=[f'{input_name}_imag_unsq'],
            outputs=[output_imag_name],
            axes=[2]
        )
        nodes.append(squeeze_imag)

        return nodes

    def _create_interference_scoring(
        self,
        q_real: str,
        q_imag: str,
        k_real: str,
        k_imag: str,
        output_name: str,
        seq_len: int
    ) -> list:
        """Create ONNX nodes for interference-based scoring"""
        nodes = []

        # Complex inner product: <q|k> = sum(conj(q) * k)
        # Real part: q_real * k_real + q_imag * k_imag
        # Imag part: q_real * k_imag - q_imag * k_real

        # Transpose K for batch matmul: [seq_len, num_basis] -> [num_basis, seq_len]
        transpose_k_real = helper.make_node(
            'Transpose',
            inputs=[k_real],
            outputs=[f'{k_real}_T'],
            perm=[1, 0]
        )
        nodes.append(transpose_k_real)

        transpose_k_imag = helper.make_node(
            'Transpose',
            inputs=[k_imag],
            outputs=[f'{k_imag}_T'],
            perm=[1, 0]
        )
        nodes.append(transpose_k_imag)

        # Real part of inner product: Q_real @ K_real.T + Q_imag @ K_imag.T
        qr_kr = helper.make_node(
            'MatMul',
            inputs=[q_real, f'{k_real}_T'],
            outputs=['qr_kr']
        )
        nodes.append(qr_kr)

        qi_ki = helper.make_node(
            'MatMul',
            inputs=[q_imag, f'{k_imag}_T'],
            outputs=['qi_ki']
        )
        nodes.append(qi_ki)

        inner_real = helper.make_node(
            'Add',
            inputs=['qr_kr', 'qi_ki'],
            outputs=['inner_real']
        )
        nodes.append(inner_real)

        # Imag part of inner product: Q_real @ K_imag.T - Q_imag @ K_real.T
        qr_ki = helper.make_node(
            'MatMul',
            inputs=[q_real, f'{k_imag}_T'],
            outputs=['qr_ki']
        )
        nodes.append(qr_ki)

        qi_kr = helper.make_node(
            'MatMul',
            inputs=[q_imag, f'{k_real}_T'],
            outputs=['qi_kr']
        )
        nodes.append(qi_kr)

        inner_imag = helper.make_node(
            'Sub',
            inputs=['qr_ki', 'qi_kr'],
            outputs=['inner_imag']
        )
        nodes.append(inner_imag)

        # Magnitude squared: |<q|k>|^2 = real^2 + imag^2
        real_sq = helper.make_node(
            'Mul',
            inputs=['inner_real', 'inner_real'],
            outputs=['inner_real_sq']
        )
        nodes.append(real_sq)

        imag_sq = helper.make_node(
            'Mul',
            inputs=['inner_imag', 'inner_imag'],
            outputs=['inner_imag_sq']
        )
        nodes.append(imag_sq)

        mag_sq = helper.make_node(
            'Add',
            inputs=['inner_real_sq', 'inner_imag_sq'],
            outputs=[output_name]
        )
        nodes.append(mag_sq)

        return nodes

    def _create_normalization(
        self,
        scores_name: str,
        output_name: str
    ) -> list:
        """Create ONNX nodes for QSoftmax normalization"""
        nodes = []

        eps_const = helper.make_node(
            'Constant',
            inputs=[],
            outputs=['norm_eps'],
            value=numpy_helper.from_array(np.array([1e-8], dtype=np.float32))
        )
        nodes.append(eps_const)

        if self.config.use_sparse:
            # Sparse normalization with threshold
            max_scores = helper.make_node(
                'ReduceMax',
                inputs=[scores_name],
                outputs=['max_scores'],
                axes=[1],
                keepdims=1
            )
            nodes.append(max_scores)

            threshold_ratio = helper.make_node(
                'Constant',
                inputs=[],
                outputs=['threshold_ratio'],
                value=numpy_helper.from_array(
                    np.array([self.config.interference_threshold], dtype=np.float32)
                )
            )
            nodes.append(threshold_ratio)

            threshold = helper.make_node(
                'Mul',
                inputs=['max_scores', 'threshold_ratio'],
                outputs=['threshold']
            )
            nodes.append(threshold)

            # Zero out below threshold
            mask = helper.make_node(
                'Greater',
                inputs=[scores_name, 'threshold'],
                outputs=['sparse_mask']
            )
            nodes.append(mask)

            zero_const = helper.make_node(
                'Constant',
                inputs=[],
                outputs=['zero'],
                value=numpy_helper.from_array(np.array([0.0], dtype=np.float32))
            )
            nodes.append(zero_const)

            sparse_scores = helper.make_node(
                'Where',
                inputs=['sparse_mask', scores_name, 'zero'],
                outputs=['sparse_scores']
            )
            nodes.append(sparse_scores)

            scores_to_normalize = 'sparse_scores'
        else:
            scores_to_normalize = scores_name

        # Amplitude normalization: sqrt(scores)
        add_eps = helper.make_node(
            'Add',
            inputs=[scores_to_normalize, 'norm_eps'],
            outputs=['scores_eps']
        )
        nodes.append(add_eps)

        sqrt_scores = helper.make_node(
            'Sqrt',
            inputs=['scores_eps'],
            outputs=['amplitude_scores']
        )
        nodes.append(sqrt_scores)

        # Row normalization
        row_sum = helper.make_node(
            'ReduceSum',
            inputs=['amplitude_scores'],
            outputs=['row_sum'],
            axes=[1],
            keepdims=1
        )
        nodes.append(row_sum)

        row_sum_eps = helper.make_node(
            'Add',
            inputs=['row_sum', 'norm_eps'],
            outputs=['row_sum_eps']
        )
        nodes.append(row_sum_eps)

        normalized = helper.make_node(
            'Div',
            inputs=['amplitude_scores', 'row_sum_eps'],
            outputs=[output_name]
        )
        nodes.append(normalized)

        return nodes

    def export(
        self,
        output_path: str,
        seq_len: int,
        head_dim: int,
        dynamic_axes: bool = True
    ) -> str:
        """
        Export QSoftmax attention to ONNX format

        Args:
            output_path: Path to save ONNX model
            seq_len: Sequence length (used for static shape, ignored if dynamic_axes=True)
            head_dim: Head dimension
            dynamic_axes: If True, use dynamic batch/sequence dimensions

        Returns:
            Path to saved ONNX model
        """
        nodes = []

        # Input definitions
        if dynamic_axes:
            Q_input = helper.make_tensor_value_info('Q', TensorProto.FLOAT, ['seq_len', head_dim])
            K_input = helper.make_tensor_value_info('K', TensorProto.FLOAT, ['seq_len', head_dim])
            V_input = helper.make_tensor_value_info('V', TensorProto.FLOAT, ['seq_len', head_dim])
        else:
            Q_input = helper.make_tensor_value_info('Q', TensorProto.FLOAT, [seq_len, head_dim])
            K_input = helper.make_tensor_value_info('K', TensorProto.FLOAT, [seq_len, head_dim])
            V_input = helper.make_tensor_value_info('V', TensorProto.FLOAT, [seq_len, head_dim])

        # Encoding nodes for Q
        nodes.extend(self._create_encoding_subgraph(
            'Q', 'Q_real', 'Q_imag', seq_len, head_dim
        ))

        # Encoding nodes for K
        nodes.extend(self._create_encoding_subgraph(
            'K', 'K_real', 'K_imag', seq_len, head_dim
        ))

        # Interference scoring
        nodes.extend(self._create_interference_scoring(
            'Q_real', 'Q_imag', 'K_real', 'K_imag', 'raw_scores', seq_len
        ))

        # Normalization
        nodes.extend(self._create_normalization('raw_scores', 'attn_weights'))

        # Value projection: output = attn_weights @ V
        output_node = helper.make_node(
            'MatMul',
            inputs=['attn_weights', 'V'],
            outputs=['output']
        )
        nodes.append(output_node)

        # Output definitions
        if dynamic_axes:
            output_info = helper.make_tensor_value_info('output', TensorProto.FLOAT, ['seq_len', head_dim])
            attn_info = helper.make_tensor_value_info('attn_weights', TensorProto.FLOAT, ['seq_len', 'seq_len'])
        else:
            output_info = helper.make_tensor_value_info('output', TensorProto.FLOAT, [seq_len, head_dim])
            attn_info = helper.make_tensor_value_info('attn_weights', TensorProto.FLOAT, [seq_len, seq_len])

        # Create graph
        graph = helper.make_graph(
            nodes,
            'QSoftmaxAttention',
            [Q_input, K_input, V_input],
            [output_info, attn_info]
        )

        # Create model
        model = helper.make_model(
            graph,
            opset_imports=[helper.make_opsetid('', self.config.opset_version)]
        )
        model.ir_version = 8

        # Add metadata
        model.doc_string = 'QSoftmax: Quantum-Inspired Attention for ARM'
        model.model_version = 1
        model.producer_name = 'qsoftmax_onnx'

        # Validate and save
        onnx.checker.check_model(model)
        onnx.save(model, output_path)

        print(f"ONNX model saved to: {output_path}")
        return output_path


class QSoftmaxONNXRuntime:
    """ONNX Runtime inference for QSoftmax optimized for ARM"""

    def __init__(
        self,
        model_path: str,
        execution_provider: Optional[str] = None,
        enable_profiling: bool = False
    ):
        if not ORT_AVAILABLE:
            raise ImportError(
                "onnxruntime required. Install with:\n"
                "  pip install onnxruntime  # CPU\n"
                "  pip install onnxruntime-silicon  # Apple Silicon\n"
            )

        self.platform_info = check_arm_platform()

        # Select execution provider
        if execution_provider:
            providers = [execution_provider]
        else:
            providers = [self.platform_info['recommended_provider']]

        # Session options for ARM optimization
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if enable_profiling:
            sess_options.enable_profiling = True

        # ARM-specific optimizations
        if self.platform_info['is_arm']:
            # Enable memory optimization for ARM
            sess_options.enable_mem_pattern = True
            sess_options.enable_cpu_mem_arena = True

            # Set thread count based on ARM core count
            import multiprocessing
            num_cores = multiprocessing.cpu_count()
            sess_options.intra_op_num_threads = num_cores
            sess_options.inter_op_num_threads = max(1, num_cores // 2)

        self.session = ort.InferenceSession(
            model_path,
            sess_options,
            providers=providers
        )

        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

        print(f"Loaded ONNX model with provider: {self.session.get_providers()[0]}")
        if 'platform_note' in self.platform_info:
            print(f"  {self.platform_info['platform_note']}")

    def __call__(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run QSoftmax inference

        Args:
            Q: [seq_len, head_dim] queries
            K: [seq_len, head_dim] keys
            V: [seq_len, head_dim] values

        Returns:
            output: [seq_len, head_dim]
            attn_weights: [seq_len, seq_len]
        """
        Q = Q.astype(np.float32)
        K = K.astype(np.float32)
        V = V.astype(np.float32)

        results = self.session.run(
            self.output_names,
            {'Q': Q, 'K': K, 'V': V}
        )

        return results[0], results[1]

    def benchmark(
        self,
        seq_len: int,
        head_dim: int,
        num_iterations: int = 100,
        warmup: int = 10
    ) -> Dict[str, float]:
        """Benchmark ONNX Runtime inference"""
        import time

        np.random.seed(42)
        Q = np.random.randn(seq_len, head_dim).astype(np.float32)
        K = np.random.randn(seq_len, head_dim).astype(np.float32)
        V = np.random.randn(seq_len, head_dim).astype(np.float32)

        # Warmup
        for _ in range(warmup):
            self(Q, K, V)

        # Benchmark
        times = []
        for _ in range(num_iterations):
            start = time.perf_counter()
            self(Q, K, V)
            end = time.perf_counter()
            times.append((end - start) * 1000)

        return {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'median_ms': np.median(times),
            'provider': self.session.get_providers()[0],
            'seq_len': seq_len,
            'head_dim': head_dim,
        }


def convert_pytorch_qsoftmax_to_onnx(
    output_path: str,
    seq_len: int = 512,
    head_dim: int = 64
) -> str:
    """
    Helper function to export QSoftmax to ONNX

    Usage:
        convert_pytorch_qsoftmax_to_onnx('qsoftmax.onnx', seq_len=512, head_dim=64)
    """
    config = QSoftmaxONNXConfig()
    exporter = QSoftmaxONNXExporter(config)
    return exporter.export(output_path, seq_len, head_dim)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='QSoftmax ONNX Export and Runtime')
    parser.add_argument('--export', type=str, help='Export ONNX model to path')
    parser.add_argument('--benchmark', type=str, help='Benchmark ONNX model at path')
    parser.add_argument('--seq-len', type=int, default=512)
    parser.add_argument('--head-dim', type=int, default=64)
    parser.add_argument('--iterations', type=int, default=100)
    parser.add_argument('--info', action='store_true', help='Show platform info')

    args = parser.parse_args()

    if args.info:
        print("Platform Information:")
        print("=" * 50)
        info = check_arm_platform()
        for k, v in info.items():
            print(f"  {k}: {v}")
        print()

    if args.export:
        if not ONNX_AVAILABLE:
            print("Error: onnx package required. Install with: pip install onnx")
            exit(1)

        print(f"Exporting QSoftmax to ONNX: {args.export}")
        convert_pytorch_qsoftmax_to_onnx(args.export, args.seq_len, args.head_dim)

    if args.benchmark:
        if not ORT_AVAILABLE:
            print("Error: onnxruntime required. Install with: pip install onnxruntime")
            exit(1)

        print(f"\nBenchmarking: {args.benchmark}")
        print(f"  seq_len={args.seq_len}, head_dim={args.head_dim}, iterations={args.iterations}")
        print()

        runtime = QSoftmaxONNXRuntime(args.benchmark)
        results = runtime.benchmark(args.seq_len, args.head_dim, args.iterations)

        print("Results:")
        print(f"  Provider: {results['provider']}")
        print(f"  Mean latency: {results['mean_ms']:.3f} ms")
        print(f"  Std: {results['std_ms']:.3f} ms")
        print(f"  Min: {results['min_ms']:.3f} ms")
        print(f"  Max: {results['max_ms']:.3f} ms")
