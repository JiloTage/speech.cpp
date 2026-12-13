#include "kernels.h"
#include "parallel.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace irodori {
namespace {

constexpr int nearest = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

/** The square has period pi, so the sign of the sine drops out in every quadrant. */
inline __m256 sin_squared(__m256 x) {
    const __m256 magnitude = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    if (_mm256_movemask_ps(_mm256_cmp_ps(magnitude, _mm256_set1_ps(8192.0f), _CMP_GT_OQ))) {
        // Large arguments need the full range reduction in libm.
        alignas(32) float a[8];
        _mm256_store_ps(a, x);
        for (float & value : a) value = std::sin(value);
        const __m256 s = _mm256_load_ps(a);
        return _mm256_mul_ps(s, s);
    }
    const __m256 q = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.63661977236758f)), nearest);
    // Splitting pi/2 preserves the low bits when x is close to a multiple of pi/2.
    __m256 r = _mm256_fnmadd_ps(q, _mm256_set1_ps(1.5707963705062866f), x);
    r = _mm256_fmadd_ps(q, _mm256_set1_ps(4.371138828673793e-8f), r);
    const __m256 z = _mm256_mul_ps(r, r);
    __m256 p = _mm256_fmadd_ps(z, _mm256_set1_ps(1.0f / 362880), _mm256_set1_ps(-1.0f / 5040));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(1.0f / 120));
    p = _mm256_fmadd_ps(p, z, _mm256_set1_ps(-1.0f / 6));
    const __m256 s = _mm256_fmadd_ps(_mm256_mul_ps(r, z), p, r);
    const __m256 square = _mm256_mul_ps(s, s);
    const __m256 odd = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvttps_epi32(q), 31));
    return _mm256_blendv_ps(square, _mm256_sub_ps(_mm256_set1_ps(1.0f), square), odd);
}

void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha) {
    const int64_t rows = std::max<int64_t>(1, 8192 / std::max<int64_t>(1, c));
    parallel_for((t + rows - 1) / rows, [&](int64_t block) {
        for (int64_t row = block * rows; row < std::min(t, (block + 1) * rows); ++row) {
            const float * in = x + row * c;
            float * out = y + row * c;
            int64_t i = 0;
            for (; i + 8 <= c; i += 8) {
                const __m256 a = _mm256_loadu_ps(in + i);
                const __m256 s2 = sin_squared(_mm256_mul_ps(a, _mm256_loadu_ps(alpha + i)));
                _mm256_storeu_ps(out + i, _mm256_fmadd_ps(s2, _mm256_loadu_ps(inv_alpha + i), a));
            }
            for (; i < c; ++i) {
                const float s = std::sin(in[i] * alpha[i]);
                out[i] = in[i] + s * s * inv_alpha[i];
            }
        }
    });
}

/** Both softmax and the symmetric form of sigmoid need exp only for x <= 0. */
inline __m256 exp_negative(__m256 x) {
    // Exponents smaller than the normal float range contribute zero, including softmax padding.
    const __m256 floor = _mm256_set1_ps(-87.33654f);
    const __m256 v = _mm256_max_ps(floor, x);
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(v, _mm256_set1_ps(1.44269504088896f)), nearest);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.6931471824645996f), v);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(1.904654323148236e-9f), r);
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0f / 5040), _mm256_set1_ps(1.0f / 720));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(_mm256_mul_ps(r, r), p, _mm256_add_ps(one, r));
    const __m256i exponent = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127));
    const __m256 factor = _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23));
    return _mm256_andnot_ps(_mm256_cmp_ps(x, floor, _CMP_LT_OQ), _mm256_mul_ps(p, factor));
}

template <bool swiglu> void gate(float * a, const float * b, int64_t n) {
    constexpr int64_t chunk = 8192;
    parallel_for((n + chunk - 1) / chunk, [&](int64_t block) {
        const int64_t end = std::min(n, (block + 1) * chunk);
        int64_t i = block * chunk;
        for (; i + 8 <= end; i += 8) {
            const __m256 x = _mm256_loadu_ps(a + i);
            const __m256 other = _mm256_loadu_ps(b + i);
            const __m256 g = swiglu ? x : other;
            const __m256 e = exp_negative(_mm256_or_ps(g, _mm256_set1_ps(-0.0f)));
            const __m256 one = _mm256_set1_ps(1.0f);
            const __m256 sigmoid = _mm256_div_ps(_mm256_blendv_ps(one, e, g), _mm256_add_ps(one, e));
            const __m256 gated = _mm256_mul_ps(x, sigmoid);
            _mm256_storeu_ps(a + i, swiglu ? _mm256_mul_ps(gated, other) : gated);
        }
        for (; i < end; ++i) {
            const float sigmoid = 1.0f / (1.0f + std::exp(-(swiglu ? a[i] : b[i])));
            a[i] = a[i] * sigmoid * (swiglu ? b[i] : 1.0f);
        }
    });
}

/** A tile of four queries and sixteen columns keeps eight sums in independent registers for both products. */
void product(const float * a, int64_t stride, const float * b, int64_t depth, int64_t cols,
             float * out, int64_t pitch, int64_t rows, const float * scales) {
    for (int64_t j = 0; j < cols; j += 16) {
        __m256 lo[4] = {}, hi[4] = {};
        for (int64_t d = 0; d < depth; ++d) {
            const __m256 l = _mm256_loadu_ps(b + d * cols + j);
            const __m256 h = _mm256_loadu_ps(b + d * cols + j + 8);
            for (int r = 0; r < 4; ++r) {
                const __m256 w = _mm256_set1_ps(a[r * stride + d]);
                lo[r] = _mm256_fmadd_ps(w, l, lo[r]);
                hi[r] = _mm256_fmadd_ps(w, h, hi[r]);
            }
        }
        for (int64_t r = 0; r < rows; ++r) {
            const __m256 scale = _mm256_set1_ps(scales[r]);
            _mm256_storeu_ps(out + r * pitch + j, _mm256_mul_ps(lo[r], scale));
            _mm256_storeu_ps(out + r * pitch + j + 8, _mm256_mul_ps(hi[r], scale));
        }
    }
}

/** Normalization is deferred until after the value product. */
float softmax(float * scores, int64_t count, int64_t padded) {
    std::fill(scores + count, scores + padded, -INFINITY);
    __m256 high = _mm256_set1_ps(-INFINITY);
    for (int64_t i = 0; i < padded; i += 8) high = _mm256_max_ps(high, _mm256_loadu_ps(scores + i));
    high = _mm256_max_ps(high, _mm256_permute2f128_ps(high, high, 1));
    high = _mm256_max_ps(high, _mm256_permute_ps(high, 0x4e));
    high = _mm256_max_ps(high, _mm256_permute_ps(high, 0xb1));
    __m256 sum = _mm256_setzero_ps();
    for (int64_t i = 0; i < padded; i += 8) {
        const __m256 weight = exp_negative(_mm256_sub_ps(_mm256_loadu_ps(scores + i), high));
        _mm256_storeu_ps(scores + i, weight);
        sum = _mm256_add_ps(sum, weight);
    }
    __m128 half = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    half = _mm_hadd_ps(half, half);
    return 1.0f / _mm_cvtss_f32(_mm_hadd_ps(half, half));
}

void attention(const float * q, int64_t n_q, const float * k, const float * v, int64_t n_kv, int64_t heads,
               int64_t dim, float scale, float * y) {
    const int64_t width = heads * dim;
    if (n_kv == 0) {
        std::fill_n(y, n_q * width, 0.0f);
        return;
    }
    const int64_t keys = (n_kv + 15) / 16 * 16;
    const int64_t channels = (dim + 15) / 16 * 16;
    parallel_for(heads, [&](int64_t h) {
        std::vector<float> kt(size_t(dim * keys)), values(size_t(n_kv * channels));
        std::vector<float> queries(size_t(4 * dim)), scores(size_t(4 * keys)), output(size_t(4 * channels));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t offset = j * width + h * dim;
            for (int64_t d = 0; d < dim; ++d) kt[size_t(d * keys + j)] = k[offset + d];
            std::copy_n(v + offset, dim, values.data() + j * channels);
        }
        const float scales[4] = {scale, scale, scale, scale};
        for (int64_t i = 0; i < n_q; i += 4) {
            const int64_t rows = std::min<int64_t>(4, n_q - i);
            for (int64_t r = 0; r < rows; ++r) {
                std::copy_n(q + (i + r) * width + h * dim, dim, queries.data() + r * dim);
            }
            product(queries.data(), dim, kt.data(), dim, keys, scores.data(), keys, rows, scales);
            float inv[4];
            for (int64_t r = 0; r < rows; ++r) inv[r] = softmax(scores.data() + r * keys, n_kv, keys);
            product(scores.data(), keys, values.data(), n_kv, channels, output.data(), channels, rows, inv);
            for (int64_t r = 0; r < rows; ++r) {
                std::copy_n(output.data() + r * channels, dim, y + (i + r) * width + h * dim);
            }
        }
    });
}

}  // namespace

void avx2_math(Kernels & k) {
    k.snake = snake;
    k.attention = attention;
    k.swiglu = gate<true>;
    k.sigmoid_gate = gate<false>;
}

}  // namespace irodori
