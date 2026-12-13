// Compares the AVX2 kernels with the plain kernels on deterministic inputs.
// Usage: avx2-check

#include "kernels.h"
#include "numeric.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace irodori {
Kernels avx2_kernels();
}

namespace {

using namespace irodori;
using Values = std::vector<float>;

Values samples(std::mt19937 & rng, int n, float scale = 1.0f) {
    std::normal_distribution<float> dist(0, scale);
    Values x(n);
    for (float & v : x) v = dist(rng);
    return x;
}

// A packed weight can borrow its source storage for the whole run.
struct Weight {
    Values f32;
    std::vector<uint16_t> f16;
    Packed packed;

    Weight(const Kernels & k, std::mt19937 & rng, Format format, int in, int out, int taps)
        : f32(samples(rng, in * out * taps, 0.5f / std::sqrt(float(in * taps)))) {
        Source src{DType::F32, f32.data(), in, out, taps};
        if (format == Format::F16) {
            for (float v : f32) f16.push_back(f16_bits(v));
            src = {DType::F16, f16.data(), in, out, taps};
        }
        k.pack(src, format, packed);
    }
};

struct Activation {
    Values alpha, inverse;

    Activation(std::mt19937 & rng, int channels) : alpha(samples(rng, channels)) {
        for (float & a : alpha) {
            a = 0.25f + std::abs(a);
            inverse.push_back(1.0f / a);
        }
    }

    Snake snake() const { return {alpha.data(), inverse.data()}; }
};

struct Shape {
    int frames, in, out;
};

struct Result {
    const char * name;
    Values values;
};

std::vector<Result> run(const Kernels & k, Format format, Shape shape) {
    std::mt19937 rng(42);
    const auto [t, in, out] = shape;
    const Values x = samples(rng, t * in);
    const Values b1 = samples(rng, out, 0.1f), b2 = samples(rng, in, 0.1f);
    const Activation first(rng, in), second(rng, out);
    const Weight conv(k, rng, format, in, out, 7), linear(k, rng, format, out, in, 1);
    constexpr int stride = 4;
    const Weight up(k, rng, format, in, out, 2 * stride);

    std::vector<Result> results;
    auto output = [&](const char * name, int n) {
        results.push_back({name, Values(n, NAN)});
        return results.back().values.data();
    };
    Values work(t * in);
    k.conv1d(x.data(), t, conv.packed, b1.data(), 3, output("conv1d", t * out));
    k.conv_transpose(x.data(), t, up.packed, b1.data(), stride, output("transpose", t * stride * out));
    k.snake(x.data(), output("snake", t * in), t, in, first.alpha.data(), first.inverse.data());
    Values y = x;
    k.snake(y.data(), y.data(), t, in, first.alpha.data(), first.inverse.data());
    results.push_back({"snake in place", y});
    k.snake_conv1d(x.data(), t, first.snake(), work.data(), conv.packed, b1.data(), 3,
                   output("snake conv1d", t * out));
    y = x;
    k.snake_conv_transpose(y.data(), t, first.snake(), y.data(), up.packed, b1.data(), stride,
                           output("snake transpose", t * stride * out));
    const Values hidden = samples(rng, t * out);
    k.conv1d(hidden.data(), t, linear.packed, b2.data(), 1, output("linear", t * in));
    const ResidualUnit units[] = {
        {first.snake(), &conv.packed, b1.data(), 1, second.snake(), &linear.packed, b2.data()},
        {first.snake(), &conv.packed, b1.data(), 3, second.snake(), &linear.packed, b2.data()},
    };
    y = x;
    k.residual_units(y.data(), t, units, 2, work.data());
    results.push_back({"residual units", y});
    return results;
}

std::vector<Result> transformer(const Kernels & k, int nq, int nkv, int dim) {
    std::mt19937 rng(7);
    constexpr int heads = 3;
    const int width = heads * dim;
    const Values q = samples(rng, nq * width), key = samples(rng, nkv * width), v = samples(rng, nkv * width);
    Values attention(q.size(), NAN);
    k.attention(q.data(), nq, key.data(), v.data(), nkv, heads, dim, 1.0f / std::sqrt(float(dim)), attention.data());
    Values a = samples(rng, nq * width, 4.0f), y = a;
    const Values b = samples(rng, nq * width, 4.0f);
    k.swiglu(a.data(), b.data(), nq * width);
    k.sigmoid_gate(y.data(), b.data(), nq * width);
    return {{"attention", attention}, {"swiglu", a}, {"sigmoid gate", y}};
}

bool compare(const std::vector<Result> & reference, const std::vector<Result> & actual) {
    bool ok = true;
    for (size_t j = 0; j < reference.size(); ++j) {
        const auto & ref = reference[j];
        double worst = 0, signal = 0, noise = 0;
        for (size_t i = 0; i < ref.values.size(); ++i) {
            const double value = ref.values[i];
            const double error = actual[j].values[i] - value;
            if (!std::isfinite(error)) {
                std::fprintf(stderr, "%s failed at index %zu with a nonfinite difference\n", ref.name, i);
                return false;
            }
            worst = std::max(worst, std::abs(error));
            signal += value * value;
            noise += error * error;
        }
        // Reordering float products changes their rounding. A single wrong tail lane can hide in the total noise.
        const double snr = noise == 0 ? INFINITY : 10 * std::log10(signal / noise);
        const bool pass = snr >= 100 && worst <= 1e-4;
        std::printf("  %-16s SNR %7.2f dB  max %.9g  %s\n", ref.name, snr, worst, pass ? "ok" : "FAILED");
        ok &= pass;
    }
    return ok;
}

}  // namespace

int main() {
    using namespace irodori;
    set_threads(4);
    const Kernels & plain = plain_kernels();
    const Kernels fast = avx2_kernels();
    bool ok = true;
    for (Format format : {Format::F16, Format::F32}) {
        for (Shape s : {Shape{32, 64, 32}, Shape{19, 37, 23}, Shape{1, 5, 3}}) {
            std::printf("%s %s frames=%d in=%d out=%d\n", fast.name, format == Format::F16 ? "F16" : "F32",
                        s.frames, s.in, s.out);
            ok &= compare(run(plain, format, s), run(fast, format, s));
        }
    }
    // Exercise a partial depth strip, a partial output panel and a row
    // remainders. Split each projection at row 96 and require identical sums
    // when the same frames go through the one-row path.
    for (Format format : {Format::F16, Format::F32}) {
        constexpr int in = 1031, out = 35, frames = 107;
        auto projection = [&](const Kernels & k, bool separate) {
            std::mt19937 rng(43);
            Weight w(k, rng, format, in, out, 1);
            Values x = samples(rng, frames * in), b = samples(rng, out, 0.1f), y(frames * out, NAN);
            const int step = separate ? 1 : frames;
            for (int i = 0; i < frames; i += step)
                k.conv1d(x.data() + i * in, step, w.packed, b.data(), 1, y.data() + i * out);
            return Result{"projection", std::move(y)};
        };
        const auto actual = projection(fast, false);
        ok &= compare({projection(plain, false)}, {actual});
        if (actual.values != projection(fast, true).values) {
            std::fprintf(stderr, "projection changed when split into individual rows\n");
            ok = false;
        }
        ok &= compare(run(plain, format, {773, 19, 21}), run(fast, format, {773, 19, 21}));
    }
    // Two complete panels and a tail, with distinct scales and signs in each block.
    std::vector<Q8Block> blocks(37 * 2);
    int index = 0;
    for (auto & block : blocks) {
        block.d = f16_bits((1 + index % 11) * 0.00031f);
        for (auto & q : block.q) q = int((index++ * 71) % 256) - 128;
    }
    auto quantized = [&](const Kernels & k) {
        Packed weight;
        k.pack({DType::Q8_0, blocks.data(), 64, 37, 1}, Format::F16, weight);
        std::mt19937 rng(12);
        Values x = samples(rng, 199 * 64), bias(37), y(199 * 37);
        k.conv1d(x.data(), 199, weight, bias.data(), 1, y.data());
        return Result{"Q8_0", std::move(y)};
    };
    ok &= compare({quantized(plain)}, {quantized(fast)});
    for (int dim : {64, 13}) {
        const int nq = dim == 64 ? 16 : 11, nkv = dim == 64 ? 32 : 17;
        std::printf("%s queries=%d keys=%d head_dim=%d\n", fast.name, nq, nkv, dim);
        ok &= compare(transformer(plain, nq, nkv, dim), transformer(fast, nq, nkv, dim));
    }
    return ok ? 0 : 1;
}
