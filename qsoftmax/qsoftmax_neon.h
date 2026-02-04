/**
 * qsoftmax_neon.h
 * QSoftmax: NEON-optimized Quantum-Inspired Softmax
 *
 * Replaces standard softmax with interference-based scoring
 * to address the O(√log L) attention dilution problem.
 */

#ifndef QSOFTMAX_NEON_H
#define QSOFTMAX_NEON_H

#include <arm_neon.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "qsoftmax_types.h"

// OpenMP support (optional)
#ifdef _OPENMP
#include <omp.h>
#else
#define omp_get_thread_num() 0
#define omp_get_num_threads() 1
#endif

// macOS compatible aligned allocation
#ifndef aligned_alloc
static inline void* aligned_alloc_compat(size_t alignment, size_t size) {
    void* ptr = NULL;
    posix_memalign(&ptr, alignment, size);
    return ptr;
}
#define aligned_alloc(a, s) aligned_alloc_compat(a, s)
#endif

// ============================================================================
// NEON COMPLEX ARITHMETIC
// ============================================================================

/**
 * NEON complex multiplication (4 complex numbers at once)
 */
static inline void neon_c32_mul_x4(
    float32x4_t a_real, float32x4_t a_imag,
    float32x4_t b_real, float32x4_t b_imag,
    float32x4_t* out_real, float32x4_t* out_imag
) {
    *out_real = vmlsq_f32(vmulq_f32(a_real, b_real), a_imag, b_imag);
    *out_imag = vmlaq_f32(vmulq_f32(a_real, b_imag), a_imag, b_real);
}

/**
 * NEON complex magnitude squared (4 at once)
 */
static inline float32x4_t neon_c32_mag_sq_x4(float32x4_t real, float32x4_t imag) {
    return vmlaq_f32(vmulq_f32(real, real), imag, imag);
}

/**
 * NEON fast inverse square root
 */
static inline float32x4_t neon_rsqrt_x4(float32x4_t x) {
    float32x4_t est = vrsqrteq_f32(x);
    est = vmulq_f32(est, vrsqrtsq_f32(vmulq_f32(x, est), est));
    est = vmulq_f32(est, vrsqrtsq_f32(vmulq_f32(x, est), est));
    return est;
}

/**
 * NEON fast sine (Taylor series)
 */
static inline float32x4_t neon_sin_fast_x4(float32x4_t x) {
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t x3 = vmulq_f32(x2, x);
    float32x4_t x5 = vmulq_f32(x3, x2);
    float32x4_t result = x;
    result = vmlsq_f32(result, x3, vdupq_n_f32(0.166666667f));
    result = vmlaq_f32(result, x5, vdupq_n_f32(0.008333333f));
    return result;
}

/**
 * NEON fast cosine (Taylor series)
 */
static inline float32x4_t neon_cos_fast_x4(float32x4_t x) {
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t x4 = vmulq_f32(x2, x2);
    float32x4_t result = vdupq_n_f32(1.0f);
    result = vmlsq_f32(result, x2, vdupq_n_f32(0.5f));
    result = vmlaq_f32(result, x4, vdupq_n_f32(0.041666667f));
    return result;
}

// ============================================================================
// QSOFTMAX ENCODING
// ============================================================================

/**
 * Encode a real vector into a QSoftmax state
 */
void qsoftmax_encode(
    const float* input,
    int dim,
    QState4D* output
) {
    int group_size = dim / 4;

    for (int basis = 0; basis < 4; basis++) {
        int start = basis * group_size;
        int end = (basis == 3) ? dim : (basis + 1) * group_size;

        float32x4_t sum_sq_vec = vdupq_n_f32(0.0f);
        float32x4_t sum_w_vec = vdupq_n_f32(0.0f);
        float32x4_t idx_vec = {0.0f, 1.0f, 2.0f, 3.0f};

        int i = start;
        for (; i + 4 <= end; i += 4) {
            float32x4_t v = vld1q_f32(&input[i]);
            sum_sq_vec = vmlaq_f32(sum_sq_vec, v, v);
            sum_w_vec = vmlaq_f32(sum_w_vec, v, idx_vec);
            idx_vec = vaddq_f32(idx_vec, vdupq_n_f32(4.0f));
        }

        float sum_sq = vaddvq_f32(sum_sq_vec);
        float sum_weighted = vaddvq_f32(sum_w_vec);

        for (; i < end; i++) {
            sum_sq += input[i] * input[i];
            sum_weighted += input[i] * (float)(i - start);
        }

        float magnitude = sqrtf(sum_sq / (end - start + 1e-8f));
        float phase = fmodf(sum_weighted / (sum_sq + 1e-8f), 2.0f * M_PI);

        output->amplitudes[basis] = c32_from_polar(magnitude, phase);
    }

    qstate4d_normalize(output);
}

/**
 * Batch encode vectors to QSoftmax states
 */
void qsoftmax_batch_encode(
    const float* inputs,
    int batch_size,
    int dim,
    QState4D* outputs
) {
    // Parallel loop (requires OpenMP)
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int b = 0; b < batch_size; b++) {
        qsoftmax_encode(&inputs[b * dim], dim, &outputs[b]);
    }
}

// ============================================================================
// QSOFTMAX INTERFERENCE SCORING
// ============================================================================

/**
 * Compute interference score between two QSoftmax states
 * Returns |⟨query|key⟩|² ∈ [0, 1]
 */
float qsoftmax_score(const QState4D* query, const QState4D* key) {
    return qstate4d_inner_product_sq(query, key);
}

/**
 * NEON batch scoring: one query vs multiple keys
 */
void qsoftmax_score_batch_neon(
    const QState4D* query,
    const QState4D* keys,
    int num_keys,
    float* scores
) {
    float32x4_t q_real = {
        query->amplitudes[0].real, query->amplitudes[1].real,
        query->amplitudes[2].real, query->amplitudes[3].real
    };
    float32x4_t q_imag = {
        query->amplitudes[0].imag, query->amplitudes[1].imag,
        query->amplitudes[2].imag, query->amplitudes[3].imag
    };
    float32x4_t q_conj_imag = vnegq_f32(q_imag);

    for (int k = 0; k < num_keys; k++) {
        float32x4_t k_real = {
            keys[k].amplitudes[0].real, keys[k].amplitudes[1].real,
            keys[k].amplitudes[2].real, keys[k].amplitudes[3].real
        };
        float32x4_t k_imag = {
            keys[k].amplitudes[0].imag, keys[k].amplitudes[1].imag,
            keys[k].amplitudes[2].imag, keys[k].amplitudes[3].imag
        };

        float32x4_t prod_real, prod_imag;
        neon_c32_mul_x4(q_real, q_conj_imag, k_real, k_imag, &prod_real, &prod_imag);

        float inner_real = vaddvq_f32(prod_real);
        float inner_imag = vaddvq_f32(prod_imag);

        scores[k] = inner_real * inner_real + inner_imag * inner_imag;
    }
}

// ============================================================================
// QSOFTMAX NORMALIZATION METHODS
// ============================================================================

/**
 * Standard QSoftmax normalization (amplitude-based)
 */
void qsoftmax_normalize_standard(float* scores, int len) {
    float sum = 0.0f;
    for (int i = 0; i < len; i++) {
        scores[i] = sqrtf(scores[i] + 1e-8f);
        sum += scores[i];
    }
    float inv_sum = 1.0f / (sum + 1e-8f);
    for (int i = 0; i < len; i++) {
        scores[i] *= inv_sum;
    }
}

/**
 * Sparse QSoftmax normalization (with threshold)
 */
void qsoftmax_normalize_sparse(float* scores, int len, float threshold_ratio) {
    float max_score = scores[0];
    for (int i = 1; i < len; i++) {
        if (scores[i] > max_score) max_score = scores[i];
    }

    float threshold = max_score * threshold_ratio;
    float sum = 0.0f;

    for (int i = 0; i < len; i++) {
        if (scores[i] < threshold) {
            scores[i] = 0.0f;
        } else {
            scores[i] = sqrtf(scores[i]);
            sum += scores[i];
        }
    }

    if (sum > 0) {
        float inv_sum = 1.0f / sum;
        for (int i = 0; i < len; i++) {
            scores[i] *= inv_sum;
        }
    }
}

// ============================================================================
// ENTANGLEMENT
// ============================================================================

void qsoftmax_entangle(QState4D* state_a, QState4D* state_b, float strength) {
    float control = c32_mag_sq(state_a->amplitudes[2]) +
                    c32_mag_sq(state_a->amplitudes[3]);
    float eff_strength = strength * control;

    float cos_theta = cosf(eff_strength * M_PI / 2);
    float sin_theta = sinf(eff_strength * M_PI / 2);

    Complex32 b01 = state_b->amplitudes[1];
    Complex32 b10 = state_b->amplitudes[2];

    state_b->amplitudes[1].real = cos_theta * b01.real - sin_theta * b10.real;
    state_b->amplitudes[1].imag = cos_theta * b01.imag - sin_theta * b10.imag;
    state_b->amplitudes[2].real = sin_theta * b01.real + cos_theta * b10.real;
    state_b->amplitudes[2].imag = sin_theta * b01.imag + cos_theta * b10.imag;

    float phase_a = c32_phase(state_a->amplitudes[3]);
    for (int i = 0; i < 4; i++) {
        float mag = c32_mag(state_b->amplitudes[i]);
        float phase = c32_phase(state_b->amplitudes[i]) + eff_strength * phase_a;
        state_b->amplitudes[i] = c32_from_polar(mag, phase);
    }

    qstate4d_normalize(state_b);
}

// ============================================================================
// QSOFTMAX FORWARD PASS
// ============================================================================

/**
 * QSoftmax attention forward pass
 */
void qsoftmax_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* output,
    int seq_len,
    int head_dim,
    const QSoftmaxConfig* config
) {
    QState4D* Q_states = (QState4D*)aligned_alloc(64, seq_len * sizeof(QState4D));
    QState4D* K_states = (QState4D*)aligned_alloc(64, seq_len * sizeof(QState4D));

    // Encode
    qsoftmax_batch_encode(Q, seq_len, head_dim, Q_states);
    qsoftmax_batch_encode(K, seq_len, head_dim, K_states);

    // Entangle keys if enabled
    if (config->mode == QSOFTMAX_ENTANGLED || config->mode == QSOFTMAX_FULL) {
        for (int i = 0; i < seq_len - 1; i++) {
            qsoftmax_entangle(&K_states[i], &K_states[i + 1], config->entanglement_strength);
        }
    }

    // Compute scores
    float* attn_scores = (float*)aligned_alloc(64, seq_len * seq_len * sizeof(float));

    // Parallel loop (requires OpenMP)
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int q_idx = 0; q_idx < seq_len; q_idx++) {
        qsoftmax_score_batch_neon(&Q_states[q_idx], K_states, seq_len,
                                   &attn_scores[q_idx * seq_len]);
    }

    // Normalize
    // Parallel loop (requires OpenMP)
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int q_idx = 0; q_idx < seq_len; q_idx++) {
        float* row = &attn_scores[q_idx * seq_len];
        if (config->mode == QSOFTMAX_SPARSE || config->mode == QSOFTMAX_FULL) {
            qsoftmax_normalize_sparse(row, seq_len, config->interference_threshold);
        } else {
            qsoftmax_normalize_standard(row, seq_len);
        }
    }

    // Apply to values
    memset(output, 0, seq_len * head_dim * sizeof(float));

    // Parallel loop (requires OpenMP)
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int q_idx = 0; q_idx < seq_len; q_idx++) {
        float* out_row = &output[q_idx * head_dim];
        const float* attn_row = &attn_scores[q_idx * seq_len];

        for (int k_idx = 0; k_idx < seq_len; k_idx++) {
            if (attn_row[k_idx] > 0) {
                const float* v_row = &V[k_idx * head_dim];
                float weight = attn_row[k_idx];

                int d = 0;
                for (; d + 4 <= head_dim; d += 4) {
                    float32x4_t out_vec = vld1q_f32(&out_row[d]);
                    float32x4_t v_vec = vld1q_f32(&v_row[d]);
                    out_vec = vmlaq_n_f32(out_vec, v_vec, weight);
                    vst1q_f32(&out_row[d], out_vec);
                }
                for (; d < head_dim; d++) {
                    out_row[d] += weight * v_row[d];
                }
            }
        }
    }

    free(Q_states);
    free(K_states);
    free(attn_scores);
}

// ============================================================================
// STANDARD SOFTMAX (FOR COMPARISON)
// ============================================================================

void softmax_forward(
    const float* Q,
    const float* K,
    const float* V,
    float* output,
    int seq_len,
    int head_dim,
    float scale
) {
    float* attn_scores = (float*)aligned_alloc(64, seq_len * seq_len * sizeof(float));

    // Parallel loop (requires OpenMP)
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int q_idx = 0; q_idx < seq_len; q_idx++) {
        for (int k_idx = 0; k_idx < seq_len; k_idx++) {
            float32x4_t sum_vec = vdupq_n_f32(0.0f);
            int d = 0;
            for (; d + 4 <= head_dim; d += 4) {
                float32x4_t q_vec = vld1q_f32(&Q[q_idx * head_dim + d]);
                float32x4_t k_vec = vld1q_f32(&K[k_idx * head_dim + d]);
                sum_vec = vmlaq_f32(sum_vec, q_vec, k_vec);
            }
            float sum = vaddvq_f32(sum_vec);
            for (; d < head_dim; d++) {
                sum += Q[q_idx * head_dim + d] * K[k_idx * head_dim + d];
            }
            attn_scores[q_idx * seq_len + k_idx] = sum * scale;
        }
    }

    // Parallel loop (requires OpenMP)
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int q_idx = 0; q_idx < seq_len; q_idx++) {
        float* row = &attn_scores[q_idx * seq_len];
        float max_val = row[0];
        for (int k = 1; k < seq_len; k++) {
            if (row[k] > max_val) max_val = row[k];
        }
        float sum = 0.0f;
        for (int k = 0; k < seq_len; k++) {
            row[k] = expf(row[k] - max_val);
            sum += row[k];
        }
        float inv_sum = 1.0f / sum;
        for (int k = 0; k < seq_len; k++) {
            row[k] *= inv_sum;
        }
    }

    memset(output, 0, seq_len * head_dim * sizeof(float));

    // Parallel loop (requires OpenMP)
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int q_idx = 0; q_idx < seq_len; q_idx++) {
        for (int k_idx = 0; k_idx < seq_len; k_idx++) {
            float weight = attn_scores[q_idx * seq_len + k_idx];
            for (int d = 0; d < head_dim; d++) {
                output[q_idx * head_dim + d] += weight * V[k_idx * head_dim + d];
            }
        }
    }

    free(attn_scores);
}

#endif // QSOFTMAX_NEON_H
