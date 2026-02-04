"""
qsoftmax.py
QSoftmax: Quantum-Inspired Softmax Alternative

A drop-in replacement for softmax that uses interference-based scoring
to address the O(√log L) attention dilution problem.
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass
import math


@dataclass
class QSoftmaxConfig:
    """Configuration for QSoftmax"""
    num_basis_states: int = 4
    entanglement_strength: float = 0.3
    interference_threshold: float = 0.1
    use_sparse: bool = True
    mode: str = "full"  # "standard", "sparse", "entangled", "full"


class QState:
    """
    Quantum state for QSoftmax
    |ψ⟩ = Σ αᵢ|i⟩ where αᵢ are complex amplitudes
    """

    def __init__(self, amplitudes: np.ndarray):
        self.amplitudes = amplitudes.astype(np.complex64)
        self.normalize()

    def normalize(self):
        norm = np.sqrt(np.sum(np.abs(self.amplitudes) ** 2) + 1e-8)
        self.amplitudes /= norm

    @property
    def probabilities(self) -> np.ndarray:
        return np.abs(self.amplitudes) ** 2

    @property
    def phases(self) -> np.ndarray:
        return np.angle(self.amplitudes)

    def inner_product(self, other: 'QState') -> complex:
        return np.sum(np.conj(self.amplitudes) * other.amplitudes)

    def interference_score(self, other: 'QState') -> float:
        return float(np.abs(self.inner_product(other)) ** 2)


def encode_vector_to_qstate(vector: np.ndarray, num_basis: int = 4) -> QState:
    """Encode real vector to quantum state"""
    dim = len(vector)
    group_size = dim // num_basis
    amplitudes = np.zeros(num_basis, dtype=np.complex64)

    for basis in range(num_basis):
        start = basis * group_size
        end = dim if basis == num_basis - 1 else (basis + 1) * group_size
        group = vector[start:end]

        magnitude = np.sqrt(np.mean(group ** 2) + 1e-8)
        energy = np.sum(group ** 2)

        if energy > 1e-8:
            weights = np.arange(len(group), dtype=np.float32)
            phase = np.sum(group * weights) / (energy + 1e-8)
            phase = phase % (2 * np.pi)
        else:
            phase = 0.0

        amplitudes[basis] = magnitude * np.exp(1j * phase)

    return QState(amplitudes)


class QSoftmax:
    """
    QSoftmax: Quantum-Inspired Softmax

    Replaces softmax(QK^T/√d) with interference-based scoring
    that is resistant to the O(√log L) dilution problem.
    """

    def __init__(self, config: Optional[QSoftmaxConfig] = None):
        self.config = config or QSoftmaxConfig()

    def encode(self, vectors: np.ndarray) -> List[QState]:
        """Encode batch of vectors to quantum states"""
        return [encode_vector_to_qstate(v, self.config.num_basis_states) for v in vectors]

    def entangle(self, state_a: QState, state_b: QState) -> None:
        """Apply entanglement between two states"""
        control = np.abs(state_a.amplitudes[-2])**2 + np.abs(state_a.amplitudes[-1])**2
        eff_strength = self.config.entanglement_strength * control

        theta = eff_strength * np.pi / 2
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        # Rotate middle basis states
        mid = len(state_b.amplitudes) // 2
        b_mid = state_b.amplitudes[mid-1:mid+1].copy()
        state_b.amplitudes[mid-1] = cos_t * b_mid[0] - sin_t * b_mid[1]
        state_b.amplitudes[mid] = sin_t * b_mid[0] + cos_t * b_mid[1]

        # Phase entanglement
        phase_a = np.angle(state_a.amplitudes[-1])
        for i in range(len(state_b.amplitudes)):
            mag = np.abs(state_b.amplitudes[i])
            phase = np.angle(state_b.amplitudes[i]) + eff_strength * phase_a
            state_b.amplitudes[i] = mag * np.exp(1j * phase)

        state_b.normalize()

    def compute_scores(self, Q_states: List[QState], K_states: List[QState]) -> np.ndarray:
        """Compute interference scores between all Q-K pairs"""
        num_q, num_k = len(Q_states), len(K_states)
        scores = np.zeros((num_q, num_k), dtype=np.float32)

        for i, q in enumerate(Q_states):
            for j, k in enumerate(K_states):
                scores[i, j] = q.interference_score(k)

        return scores

    def normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalize interference scores to attention weights"""
        if self.config.use_sparse:
            max_scores = np.max(scores, axis=-1, keepdims=True)
            threshold = max_scores * self.config.interference_threshold
            scores = np.where(scores < threshold, 0.0, scores)

        # Amplitude normalization (sqrt instead of exp)
        scores = np.sqrt(scores + 1e-8)
        row_sums = np.sum(scores, axis=-1, keepdims=True)
        return scores / (row_sums + 1e-8)

    def forward(
        self,
        Q: np.ndarray,
        K: np.ndarray,
        V: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        QSoftmax forward pass

        Args:
            Q: [seq_len, head_dim] queries
            K: [seq_len, head_dim] keys
            V: [seq_len, head_dim] values

        Returns:
            output: [seq_len, head_dim]
            attn_weights: [seq_len, seq_len]
        """
        seq_len = Q.shape[0]

        # Encode to quantum states
        Q_states = self.encode(Q)
        K_states = self.encode(K)

        # Apply entanglement
        if self.config.mode in ["entangled", "full"]:
            for i in range(seq_len - 1):
                self.entangle(K_states[i], K_states[i + 1])

        # Compute scores
        scores = self.compute_scores(Q_states, K_states)

        # Normalize
        attn_weights = self.normalize_scores(scores)

        # Apply to values
        output = attn_weights @ V

        return output, attn_weights

    def __call__(self, Q, K, V):
        return self.forward(Q, K, V)


class StandardSoftmax:
    """Standard softmax attention for comparison"""

    def __init__(self, head_dim: int):
        self.scale = 1.0 / np.sqrt(head_dim)

    def forward(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores = (Q @ K.T) * self.scale
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        output = attn_weights @ V
        return output, attn_weights

    def __call__(self, Q, K, V):
        return self.forward(Q, K, V)


# ============================================================================
# ALTERNATIVE ATTENTION METHODS FOR COMPARISON
# ============================================================================

class LinearAttention:
    """Linear attention (O(L) complexity)"""

    def __init__(self, head_dim: int, feature_map: str = "elu"):
        self.head_dim = head_dim
        self.feature_map = feature_map

    def _phi(self, x: np.ndarray) -> np.ndarray:
        """Feature map for linear attention"""
        if self.feature_map == "elu":
            return np.where(x > 0, x + 1, np.exp(np.clip(x, -10, 10)))
        elif self.feature_map == "relu":
            return np.maximum(x, 0) + 1e-6
        else:
            return np.abs(x) + 1e-6

    def forward(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Linear attention: O(L) instead of O(L²)
        Uses kernel trick: softmax(QK^T)V ≈ φ(Q)(φ(K)^T V) / φ(Q)(φ(K)^T 1)
        """
        Q_prime = self._phi(Q)  # [seq_len, head_dim]
        K_prime = self._phi(K)  # [seq_len, head_dim]

        # Compute KV product: [head_dim, head_dim]
        KV = K_prime.T @ V  # [head_dim, head_dim]

        # Compute normalization: sum of K_prime per query
        # K_sum: [head_dim] -> need to compute Q_prime @ K_prime.T @ 1
        K_sum = np.sum(K_prime, axis=0)  # [head_dim]

        # Output: Q_prime @ KV / (Q_prime @ K_sum)
        numerator = Q_prime @ KV  # [seq_len, head_dim]
        denominator = (Q_prime @ K_sum).reshape(-1, 1) + 1e-8  # [seq_len, 1]

        output = numerator / denominator

        # Reconstruct attention weights for analysis
        # attn = Q_prime @ K_prime.T, then normalize each row
        attn_weights = Q_prime @ K_prime.T  # [seq_len, seq_len]
        attn_weights = attn_weights / (np.sum(attn_weights, axis=-1, keepdims=True) + 1e-8)

        return output, attn_weights

    def __call__(self, Q, K, V):
        return self.forward(Q, K, V)


class SparsemaxAttention:
    """Sparsemax attention (sparse softmax alternative)"""

    def __init__(self, head_dim: int):
        self.scale = 1.0 / np.sqrt(head_dim)

    def _sparsemax(self, z: np.ndarray) -> np.ndarray:
        """Sparsemax activation"""
        sorted_z = np.sort(z)[::-1]
        cumsum = np.cumsum(sorted_z)
        k = np.arange(1, len(z) + 1)
        support = sorted_z - (cumsum - 1) / k > 0
        k_max = np.max(np.where(support)[0]) + 1
        tau = (cumsum[k_max - 1] - 1) / k_max
        return np.maximum(z - tau, 0)

    def forward(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores = (Q @ K.T) * self.scale
        attn_weights = np.array([self._sparsemax(row) for row in scores])
        output = attn_weights @ V
        return output, attn_weights

    def __call__(self, Q, K, V):
        return self.forward(Q, K, V)


class SigmoidAttention:
    """Sigmoid attention (used in some recent works)"""

    def __init__(self, head_dim: int, bias: float = -3.0):
        self.scale = 1.0 / np.sqrt(head_dim)
        self.bias = bias

    def forward(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores = (Q @ K.T) * self.scale + self.bias
        attn_weights = 1 / (1 + np.exp(-scores))
        # Normalize rows
        attn_weights = attn_weights / (np.sum(attn_weights, axis=-1, keepdims=True) + 1e-8)
        output = attn_weights @ V
        return output, attn_weights

    def __call__(self, Q, K, V):
        return self.forward(Q, K, V)


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def analyze_attention(attn_weights: np.ndarray, name: str = "Attention") -> Dict:
    """Analyze attention weight distribution"""
    flat = attn_weights.flatten()
    nonzero = flat[flat > 1e-8]

    stats = {
        'name': name,
        'max': float(np.max(attn_weights)),
        'min_nonzero': float(np.min(nonzero)) if len(nonzero) > 0 else 0,
        'mean': float(np.mean(attn_weights)),
        'std': float(np.std(attn_weights)),
        'sparsity': float(np.mean(attn_weights < 1e-6)),
        'num_nonzero': int(np.sum(attn_weights > 1e-6)),
    }

    # Entropy
    p = attn_weights[attn_weights > 1e-10]
    stats['entropy'] = float(-np.sum(p * np.log2(p))) if len(p) > 0 else 0

    # Top-k mass
    sorted_weights = np.sort(flat)[::-1]
    for k in [1, 5, 10, 50]:
        stats[f'top_{k}_mass'] = float(np.sum(sorted_weights[:k]))

    return stats


def create_needle_test(
    seq_len: int,
    head_dim: int,
    needle_query_idx: int = 0,
    needle_key_idx: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Create needle-in-haystack test data"""
    if needle_key_idx is None:
        needle_key_idx = seq_len // 2

    np.random.seed(42)
    Q = np.random.randn(seq_len, head_dim).astype(np.float32) * 0.5
    K = np.random.randn(seq_len, head_dim).astype(np.float32) * 0.5
    V = np.random.randn(seq_len, head_dim).astype(np.float32) * 0.5

    # Create needle
    K[needle_key_idx] = Q[needle_query_idx] * 1.5 + np.random.randn(head_dim) * 0.1

    return Q, K, V, needle_key_idx


if __name__ == "__main__":
    # Quick test
    print("QSoftmax Quick Test")
    print("=" * 50)

    Q, K, V, needle_idx = create_needle_test(256, 64)

    qsoftmax = QSoftmax()
    softmax = StandardSoftmax(64)

    q_out, q_attn = qsoftmax(Q, K, V)
    s_out, s_attn = softmax(Q, K, V)

    print(f"QSoftmax needle attention: {q_attn[0, needle_idx]:.6f}")
    print(f"Softmax needle attention:  {s_attn[0, needle_idx]:.6f}")
    print(f"Ratio: {q_attn[0, needle_idx] / s_attn[0, needle_idx]:.1f}x")
