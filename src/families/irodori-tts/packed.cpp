#include "packed.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#define irodori packed_irodori
#include "packed/src/codec.h"
#include "packed/src/dit.h"
#undef irodori

namespace packed_irodori { Kernels avx2_kernels(); }

namespace irodori {
namespace {
namespace cpu = packed_irodori;

class Packed final : public PackedCpu {
public:
    Packed(const std::string & path, const cpu::Kernels & kernels, int threads, int margin)
        : threads_(threads), file_(path), kernels_(kernels), dit_(file_, kernels_), codec_(file_, kernels_) {
        file_.release();
        if (!dit_.meanflow() || codec_.reach() > margin) throw std::runtime_error("incompatible Irodori CPU model");
    }

    int first_frames() const override {
        // Allow more time for the next decoder window on the narrower SIMD path.
        return std::string(kernels_.name) == "avx2" ? 12 : 8;
    }

    std::vector<float> sample(const Conditions & c, std::vector<float> x, int frames, const std::vector<float> & times,
                              const std::function<bool(double)> & progress, bool held_opening) override {
        cpu::set_threads(threads_);
        if (progress && !progress(0)) return {};
        cpu::Conditions input;
        input.text = c.text;
        input.text_tokens = c.text_tokens;
        const bool reuse = voice_.matches(c);
        if (!reuse) {
            input.speaker = c.speaker;
            input.speaker_tokens = c.speaker_tokens;
            input.style = c.style;
            input.style_tokens = c.style_tokens;
        }
        input.prefix = c.prefix;
        input.prefix_tokens = c.prefix_tokens;
        input.prefix_patch = c.prefix_patch;
        input.target_start = c.target_start;
        // MeanFlow uses one conditional branch. All steps share its keys and values.
        auto prepared = dit_.prepare(input);
        if (reuse) voice_.exchange(prepared);
        // A one-step continuation otherwise keeps the opening until the whole
        // step is done. Reserve one block for the final projection. Only the
        // internal playback callback receives fractional progress.
        const size_t steps = times.empty() ? 0 : times.size() - 1;
        for (size_t i = 0; i < steps; ++i) {
            const float dt = times[i + 1] - times[i];
            cpu::Dit::Block on_block;
            bool stopped = false;
            if (held_opening && progress) {
                on_block = [&](int block, const std::vector<float> &) {
                    const double fraction = double(block + 1) / (prepared.blocks.size() + 1);
                    if (!stopped) stopped = !progress((i + fraction) / steps);
                };
            }
            const auto velocity = dit_.velocity(x, frames, times[i], -dt, prepared, {cpu::Branch{}}, {}, on_block);
            if (stopped) return {};
            for (size_t j = 0; j < x.size(); ++j) x[j] += velocity[j] * dt;
            if (progress && !progress(double(i + 1) / steps)) return {};
        }
        if (reuse) {
            voice_.exchange(prepared);
        } else if (c.speaker_tokens) {
            Projection next{std::move(input.speaker), std::move(input.style), {}};
            next.data.blocks.resize(prepared.blocks.size());
            next.exchange(prepared);
            voice_ = std::move(next);
        }
        return x;
    }

    std::vector<float> decode(const std::vector<float> & latent, int64_t begin, int64_t frames) override {
        cpu::set_threads(threads_);
        return codec_.decode(latent, nullptr, begin, frames);
    }

private:
    // MeanFlow projects the speaker and style independently of the text and prefix.
    // One model serves one request at a time. Moving the token counts with the
    // buffers makes a cancelled or failed pass leave an empty cache.
    struct Projection {
        using Prepared = cpu::Dit::Prepared;
        std::vector<float> speaker, style;
        Prepared data;

        static bool equal(const std::vector<float> & a, const std::vector<float> & b) {
            return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
        }

        bool matches(const Conditions & c) const {
            return c.speaker_tokens > 0 && c.speaker_tokens == data.tokens[Prepared::Speaker] &&
                   c.style_tokens == data.tokens[Prepared::Style] && equal(c.speaker, speaker) && equal(c.style, style);
        }

        void exchange(Prepared & other) {
            for (const auto section : {Prepared::Speaker, Prepared::Style}) {
                std::swap(data.tokens[section], other.tokens[section]);
                for (size_t i = 0; i < data.blocks.size(); ++i) {
                    data.blocks[i].k[section].swap(other.blocks[i].k[section]);
                    data.blocks[i].v[section].swap(other.blocks[i].v[section]);
                }
            }
        }
    } voice_;

    int threads_;
    cpu::Gguf file_;
    cpu::Kernels kernels_;
    cpu::Dit dit_;
    cpu::Codec codec_;
};
}  // namespace

std::unique_ptr<PackedCpu> load_packed_cpu(const ModelFile & model, int threads, int margin) {
    const char * value = std::getenv("SPEECH_IRODORI_CPU");
    const std::string mode = value ? value : "off";
    if (mode == "off") return {};
    auto precision = cpu::Precision::F32;
    if (mode == "auto" || mode == "avx2") {
#if defined(__x86_64__)
        __builtin_cpu_init();
        const bool wide = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                          __builtin_cpu_supports("avx512vl");
        if (mode == "avx2" || !wide) {
            if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) {
                cpu::set_threads(threads);
                std::fprintf(stderr, "Irodori: packed avx2 f32, %d threads\n", threads);
                return std::make_unique<Packed>(model.path(), cpu::avx2_kernels(), threads, margin);
            }
            if (mode == "avx2") throw std::runtime_error("AVX2 requires AVX2, FMA and F16C");
            return {};
        }
        if (__builtin_cpu_supports("avx512vnni")) precision = cpu::Precision::Int8;
        else if (__builtin_cpu_supports("avx512bf16")) precision = cpu::Precision::BF16;
#else
        return {};
#endif
    } else {
        precision = cpu::parse_precision(mode);
    }
    cpu::set_threads(threads);
    const char * why = nullptr;
    const auto kernels = cpu::select_kernels(precision, &why);
    std::fprintf(stderr, "Irodori: packed %s %s, %d threads (%s)\n", kernels.name, cpu::precision_name(precision), threads, why);
    return std::make_unique<Packed>(model.path(), kernels, threads, margin);
}
}  // namespace irodori
