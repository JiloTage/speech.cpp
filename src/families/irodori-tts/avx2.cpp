// AVX2/FMA products for Irodori v5 MF. This translation unit is entered only
// after runtime feature detection. No process-wide -march=native is needed.
#include "kernels.h"
#include "parallel.h"
#include <immintrin.h>

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace irodori {
void avx2_math(Kernels &);

namespace {
constexpr int width = 16;
constexpr int rows = 6;
constexpr int linear_rows = 96;

// Dequantize eight output channels together, transposing 8 x 8 halfs so
// stores are contiguous even when an input row spans many cache lines.
void pack_q8(const Q8Block * src, int64_t blocks, uint16_t * dest) {
    for (int64_t b = 0; b < blocks; ++b) {
        for (int z = 0; z < kQ8Block; z += 8) {
            __m128i h[8], pairs[8], quads[8];
            for (int r = 0; r < 8; ++r) {
                const auto & q = src[r * blocks + b];
                const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(q.q + z));
                const __m256 a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                h[r] = _mm256_cvtps_ph(_mm256_mul_ps(a, _mm256_set1_ps(_cvtsh_ss(q.d))), 0);
            }
            for (int i = 0; i < 8; i += 2) {
                pairs[i] = _mm_unpacklo_epi16(h[i], h[i + 1]);
                pairs[i + 1] = _mm_unpackhi_epi16(h[i], h[i + 1]);
            }
            for (int i : {0, 1, 4, 5}) {
                quads[i] = _mm_unpacklo_epi32(pairs[i], pairs[i + 2]);
                quads[i + 2] = _mm_unpackhi_epi32(pairs[i], pairs[i + 2]);
            }
            for (int i = 0; i < 4; ++i) {
                const int j = (i % 2) * 4 + (i / 2) * 2;
                auto * row = dest + (b * kQ8Block + z + j) * width;
                _mm_storeu_si128(reinterpret_cast<__m128i *>(row), _mm_unpacklo_epi64(quads[i], quads[i + 4]));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(row + width), _mm_unpackhi_epi64(quads[i], quads[i + 4]));
            }
        }
    }
}

// Pack each tap in panels of sixteen outputs, contiguous across output channels.
// F16C expands each pair of half vectors once for six independent time positions.
void pack(const Source & w, Format format, Packed & p) {
    const bool half = format == Format::F16;
    if ((format != Format::F32 && !half) || (w.type != DType::F16 && w.type != DType::F32 && w.type != DType::Q8_0) ||
        (w.type == DType::Q8_0 && w.in % kQ8Block)) throw std::invalid_argument("invalid AVX2 weight");
    p.format = format;
    p.in = w.in;
    p.out = w.out;
    p.k = w.k;
    const int64_t panels = (w.out + width - 1) / width;
    p.store.resize(w.k * panels * w.in * width * (half ? 2 : 4));
    p.values = p.store.data();
    auto convert = [&](int64_t panel) {
        const int64_t tap = panel / panels, first = (panel % panels) * width;
        int j = 0;
        if (half && w.type == DType::Q8_0) {
            for (; j + 8 <= width && first + j + 8 <= w.out; j += 8) {
                const int64_t block = (tap * w.out + first + j) * (w.in / kQ8Block);
                pack_q8(static_cast<const Q8Block *>(w.data) + block, w.in / kQ8Block,
                        reinterpret_cast<uint16_t *>(p.store.data()) + panel * w.in * width + j);
            }
        }
        for (; j < width && first + j < w.out; ++j) {
            const int64_t src = (tap * w.out + first + j) * w.in;
            const int64_t dest = panel * w.in * width + j;
            if (w.type == DType::Q8_0) {
                const auto * q = static_cast<const Q8Block *>(w.data) + src / kQ8Block;
                for (int64_t i = 0; i < w.in; i += kQ8Block, ++q) {
                    const float scale = _cvtsh_ss(q->d);
                    for (int z = 0; z < kQ8Block; ++z) {
                        const float a = q->q[z] * scale;
                        if (half) reinterpret_cast<uint16_t *>(p.store.data())[dest + (i + z) * width] = _cvtss_sh(a, 0);
                        else reinterpret_cast<float *>(p.store.data())[dest + (i + z) * width] = a;
                    }
                }
            } else {
                for (int64_t i = 0; i < w.in; ++i) {
                    const float a = w.type == DType::F32 ? static_cast<const float *>(w.data)[src + i]
                                                        : _cvtsh_ss(static_cast<const uint16_t *>(w.data)[src + i]);
                    if (half) reinterpret_cast<uint16_t *>(p.store.data())[dest + i * width] = _cvtss_sh(a, 0);
                    else reinterpret_cast<float *>(p.store.data())[dest + i * width] = a;
                }
            }
        }
    };
    if (w.k * w.in * w.out >= 65536) parallel_for(w.k * panels, convert);
    else for (int64_t i = 0; i < w.k * panels; ++i) convert(i);
}

template<class W> inline __m256 load(const W * p) {
    if constexpr (sizeof(W) == 2) return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
    else return _mm256_loadu_ps(p);
}

template<int N, class W>
inline void accumulate(const float * x, const W * w, int64_t stride, int64_t count, __m256 (&lo)[N], __m256 (&hi)[N]) {
    for (int64_t i = 0; i < count; ++i) {
        const __m256 a = load(w + i * width), b = load(w + i * width + 8);
        for (int r = 0; r < N; ++r) {
            const __m256 v = _mm256_broadcast_ss(x + r * stride + i);
            lo[r] = _mm256_fmadd_ps(v, a, lo[r]);
            hi[r] = _mm256_fmadd_ps(v, b, hi[r]);
        }
    }
}

// Reuse a strip of weights (12 KiB for half weights) across six-row tiles.
// Partial sums stay in float until the entire input has been consumed.
template<class W>
void linear(const float * x, int64_t t, const W * w, int64_t channels, float * y, int64_t pitch, const float * bias) {
    constexpr int depth = 384;
    alignas(32) float tmp[linear_rows * width] = {};
    for (int64_t k = 0; k < channels; k += depth) {
        const int64_t limit = std::min(channels, k + depth);
        for (int64_t i = 0; i < t; i += rows) {
            float * z = tmp + i * width;
            __m256 lo[rows], hi[rows];
            for (int r = 0; r < rows; ++r) {
                lo[r] = _mm256_load_ps(z + r * width);
                hi[r] = _mm256_load_ps(z + r * width + 8);
            }
            accumulate(x + i * channels + k, w + k * width, channels, limit - k, lo, hi);
            for (int r = 0; r < rows; ++r) {
                _mm256_store_ps(z + r * width, lo[r]);
                _mm256_store_ps(z + r * width + 8, hi[r]);
            }
        }
    }
    for (int64_t i = 0; i < t; ++i) {
        for (int r = 0; r < width; ++r) y[i * pitch + r] = tmp[i * width + r] + bias[r];
    }
}

// Accumulate one tap. Use identical arithmetic for partial tiles so a decoder
// window starting on a different row yields the same samples at its boundaries.
template<int N, class W>
inline void tile(const float * x, const W * w, int64_t channels, float * y, int64_t pitch, int valid) {
    __m256 lo[N], hi[N];
    for (int r = 0; r < N; ++r) lo[r] = hi[r] = _mm256_setzero_ps();
    accumulate(x, w, channels, channels, lo, hi);
    for (int r = 0; r < N; ++r) {
        float * out = y + r * pitch;
        if (valid == width) {
            _mm256_storeu_ps(out, _mm256_add_ps(_mm256_loadu_ps(out), lo[r]));
            _mm256_storeu_ps(out + 8, _mm256_add_ps(_mm256_loadu_ps(out + 8), hi[r]));
        } else {
            float tmp[width];
            _mm256_storeu_ps(tmp, lo[r]);
            _mm256_storeu_ps(tmp + 8, hi[r]);
            for (int j = 0; j < valid; ++j) out[j] += tmp[j];
        }
    }
}

template<class W, bool up>
void products(const float * x, int64_t t, const Packed & w, const float * bias, int64_t step, float * y, bool add) {
    const int64_t panels = (w.out + width - 1) / width;
    const int64_t stride = up ? step : 1;
    const int64_t pad = up ? step / 2 : (w.k - 1) * step / 2;
    const bool projection = !up && !add && w.k == 1 && w.in >= 1024;
    const int64_t block = projection ? linear_rows : (w.in <= 192 ? 192 : 48);
    const int64_t groups = (t + block - 1) / block;
    auto run = [&](int64_t task) {
        const int64_t panel = task % panels, col = panel * width;
        const int valid = (int) std::min<int64_t>(width, w.out - col);
        const int64_t phase = task / panels % stride;
        int64_t start = task / panels / stride * block;
        const int64_t end = std::min(start + block, t);
        const int64_t pitch = stride * w.out;
        float * dst = y + phase * w.out + col;
        if (projection && valid == width && end - start >= rows) {
            const auto * weights = static_cast<const W *>(w.values) + panel * w.in * width;
            const int64_t n = (end - start) / rows * rows;
            linear(x + start * w.in, n, weights, w.in, dst + start * pitch, pitch, bias + col);
            if (start + n == end) return;
            start += n;
        }
        for (int64_t i = start; i < end; ++i) {
            float * row = dst + i * pitch;
            if (add) {
                for (int j = 0; j < valid; ++j) row[j] += bias[col + j];
            } else std::copy_n(bias + col, valid, row);
        }
        for (int64_t tap = up ? (phase + pad) % stride : 0; tap < w.k; tap += stride) {
            const int64_t delta = up ? (phase + pad - tap) / stride : tap * step - pad;
            const int64_t first = std::max(start, -delta), last = std::min(end, t - delta);
            const W * weights = static_cast<const W *>(w.values) + (tap * panels + panel) * w.in * width;
            int64_t i = first;
            for (; i + rows <= last; i += rows)
                tile<rows>(x + (i + delta) * w.in, weights, w.in, dst + i * pitch, pitch, valid);
            // Reuse the weights across the remaining rows, too. Padding the
            // input to six would read past the end of a window.
            if (i >= last) continue;
            const float * in = x + (i + delta) * w.in;
            float * out = dst + i * pitch;
            switch (last - i) {
                case 5: tile<5>(in, weights, w.in, out, pitch, valid); break;
                case 4: tile<4>(in, weights, w.in, out, pitch, valid); break;
                case 3: tile<3>(in, weights, w.in, out, pitch, valid); break;
                case 2: tile<2>(in, weights, w.in, out, pitch, valid); break;
                case 1: tile<1>(in, weights, w.in, out, pitch, valid); break;
            }
        }
    };
    // Assign whole time ranges when there are enough to occupy the
    // workers. This reuses input rows and avoids sharing output cache lines.
    if (panels > 1 && groups >= threads()) {
        parallel_for(groups, [&](int64_t g) {
            for (int64_t j = 0; j < stride * panels; ++j) run(g * stride * panels + j);
        });
        return;
    }
    const auto jobs = groups * panels * stride;
    if (t * w.in * w.out * w.k >= 65536) parallel_for(jobs, run);
    else for (int64_t i = 0; i < jobs; ++i) run(i);
}

template<bool up>
void product(const float * x, int64_t t, const Packed & w, const float * bias, int64_t step, float * y, bool add) {
    if (w.format == Format::F16) products<uint16_t, up>(x, t, w, bias, step, y, add);
    else products<float, up>(x, t, w, bias, step, y, add);
}

template<bool up>
void conv(const float * x, int64_t t, const Packed & w, const float * bias, int64_t step, float * y) {
    product<up>(x, t, w, bias, step, y, false);
}

const Kernels & math() {
    static const Kernels k = [] { Kernels m = plain_kernels(); avx2_math(m); return m; }();
    return k;
}

template<bool up>
void snake_conv(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                int64_t step, float * y) {
    math().snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    conv<up>(work, t, w, bias, step, y);
}

void residual(float * x, int64_t t, const ResidualUnit * units, int n, float * work) {
    int64_t max_channels = 0;
    for (int i = 0; i < n; ++i) max_channels = std::max(max_channels, units[i].conv1->out);
    std::unique_ptr<float[]> h(new float[t * max_channels]);
    for (int i = 0; i < n; ++i) {
        const auto & u = units[i];
        snake_conv<false>(x, t, u.snake1, work, *u.conv1, u.bias1, u.dilation, h.get());
        math().snake(h.get(), h.get(), t, u.conv2->in, u.snake2.alpha, u.snake2.inv_alpha);
        product<false>(h.get(), t, *u.conv2, u.bias2, 1, x, true);
    }
}
}  // namespace

Kernels avx2_kernels() {
    Kernels k = math();
    k.name = "avx2";
    k.precision = Precision::F32;
    k.pack = pack;
    k.conv1d = conv<false>;
    k.conv_transpose = conv<true>;
    k.snake_conv1d = snake_conv<false>;
    k.snake_conv_transpose = snake_conv<true>;
    k.residual_units = residual;
    return k;
}
}  // namespace irodori
