/**
 * qsoftmax_types.h
 * QSoftmax: Quantum-Inspired Softmax Alternative
 *
 * Core type definitions for complex-valued attention computation
 */

#ifndef QSOFTMAX_TYPES_H
#define QSOFTMAX_TYPES_H

#include <stdint.h>
#include <math.h>

// ============================================================================
// COMPLEX NUMBER REPRESENTATION
// ============================================================================

/**
 * Complex number in Cartesian form (real + imaginary)
 * Used for quantum amplitudes
 */
typedef struct {
    float real;
    float imag;
} Complex32;

/**
 * Complex number in polar form (magnitude + phase)
 * More efficient for interference calculations
 */
typedef struct {
    float magnitude;  // |z| = sqrt(real² + imag²)
    float phase;      // θ = atan2(imag, real), in radians
} ComplexPolar32;

/**
 * Double precision complex for high-accuracy operations
 */
typedef struct {
    double real;
    double imag;
} Complex64;

// ============================================================================
// QSOFTMAX STATE REPRESENTATIONS
// ============================================================================

/**
 * 4-dimensional quantum state (2-qubit analogy)
 * |ψ⟩ = α|00⟩ + β|01⟩ + γ|10⟩ + δ|11⟩
 *
 * The 4 basis states encode:
 * - |00⟩: Low magnitude, low phase alignment
 * - |01⟩: Low magnitude, high phase alignment
 * - |10⟩: High magnitude, low phase alignment
 * - |11⟩: High magnitude, high phase alignment (MATCH!)
 */
typedef struct {
    Complex32 amplitudes[4];  // α, β, γ, δ
} QState4D;

/**
 * 8-dimensional state (3-qubit) for more expressiveness
 */
typedef struct {
    Complex32 amplitudes[8];
} QState8D;

/**
 * QSoftmax state in polar form for faster interference
 */
typedef struct {
    float magnitudes[4];  // |α|, |β|, |γ|, |δ|
    float phases[4];      // θ_α, θ_β, θ_γ, θ_δ
} QState4DPolar;

// ============================================================================
// ENTANGLEMENT STRUCTURES
// ============================================================================

/**
 * Entanglement between two QSoftmax states
 */
typedef struct {
    int idx_a;
    int idx_b;
    float entanglement_strength;
    float phase_correlation;
} EntanglementPair;

/**
 * Entanglement graph for a sequence
 */
typedef struct {
    int num_tokens;
    int num_pairs;
    EntanglementPair* pairs;
    float* correlation_matrix;
} EntanglementGraph;

// ============================================================================
// QSOFTMAX CONFIGURATION
// ============================================================================

typedef enum {
    QSOFTMAX_STANDARD,      // Standard QSoftmax
    QSOFTMAX_SPARSE,        // With sparsity threshold
    QSOFTMAX_ENTANGLED,     // With entanglement
    QSOFTMAX_FULL           // All features enabled
} QSoftmaxMode;

typedef struct {
    int hidden_dim;
    int num_heads;
    int head_dim;
    int num_basis_states;       // 4 or 8

    float entanglement_strength;
    float interference_threshold;
    float phase_temperature;

    QSoftmaxMode mode;
    int use_sparse_output;
    float sparsity_ratio;
} QSoftmaxConfig;

// ============================================================================
// COMPLEX ARITHMETIC (INLINE)
// ============================================================================

static inline Complex32 c32_mul(Complex32 a, Complex32 b) {
    Complex32 r;
    r.real = a.real * b.real - a.imag * b.imag;
    r.imag = a.real * b.imag + a.imag * b.real;
    return r;
}

static inline Complex32 c32_add(Complex32 a, Complex32 b) {
    Complex32 r;
    r.real = a.real + b.real;
    r.imag = a.imag + b.imag;
    return r;
}

static inline Complex32 c32_sub(Complex32 a, Complex32 b) {
    Complex32 r;
    r.real = a.real - b.real;
    r.imag = a.imag - b.imag;
    return r;
}

static inline Complex32 c32_conj(Complex32 a) {
    Complex32 r;
    r.real = a.real;
    r.imag = -a.imag;
    return r;
}

static inline float c32_mag_sq(Complex32 a) {
    return a.real * a.real + a.imag * a.imag;
}

static inline float c32_mag(Complex32 a) {
    return sqrtf(c32_mag_sq(a));
}

static inline float c32_phase(Complex32 a) {
    return atan2f(a.imag, a.real);
}

static inline Complex32 c32_from_polar(float mag, float phase) {
    Complex32 r;
    r.real = mag * cosf(phase);
    r.imag = mag * sinf(phase);
    return r;
}

static inline Complex32 c32_scale(Complex32 a, float s) {
    Complex32 r;
    r.real = a.real * s;
    r.imag = a.imag * s;
    return r;
}

// Division: a / b = a * conj(b) / |b|²
static inline Complex32 c32_div(Complex32 a, Complex32 b) {
    float denom = c32_mag_sq(b);
    Complex32 num = c32_mul(a, c32_conj(b));
    return c32_scale(num, 1.0f / denom);
}

// Exponential: e^(a+bi) = e^a * (cos(b) + i*sin(b))
static inline Complex32 c32_exp(Complex32 a) {
    float exp_real = expf(a.real);
    Complex32 r;
    r.real = exp_real * cosf(a.imag);
    r.imag = exp_real * sinf(a.imag);
    return r;
}

// ============================================================================
// QSTATE OPERATIONS
// ============================================================================

static inline void qstate4d_normalize(QState4D* state) {
    float norm_sq = 0.0f;
    for (int i = 0; i < 4; i++) {
        norm_sq += c32_mag_sq(state->amplitudes[i]);
    }
    float inv_norm = 1.0f / sqrtf(norm_sq + 1e-8f);
    for (int i = 0; i < 4; i++) {
        state->amplitudes[i] = c32_scale(state->amplitudes[i], inv_norm);
    }
}

static inline QState4DPolar qstate4d_to_polar(QState4D state) {
    QState4DPolar polar;
    for (int i = 0; i < 4; i++) {
        polar.magnitudes[i] = c32_mag(state.amplitudes[i]);
        polar.phases[i] = c32_phase(state.amplitudes[i]);
    }
    return polar;
}

static inline float qstate4d_inner_product_sq(const QState4D* a, const QState4D* b) {
    Complex32 inner = {0.0f, 0.0f};
    for (int i = 0; i < 4; i++) {
        Complex32 term = c32_mul(c32_conj(a->amplitudes[i]), b->amplitudes[i]);
        inner = c32_add(inner, term);
    }
    return c32_mag_sq(inner);
}

#endif // QSOFTMAX_TYPES_H
