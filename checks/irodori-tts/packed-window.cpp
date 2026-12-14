// Compare boundary samples against a single uninterrupted decode of the same latent.
#include "codec.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

namespace irodori { Kernels avx2_kernels(); }

int main(int argc, char ** argv) {
    using namespace irodori;
    if (argc != 3) return 2;
    set_threads(4);
    const Gguf model(argv[1]);
    const bool avx2 = std::string(argv[2]) == "avx2";
    const auto kernels = avx2 ? avx2_kernels() : select_kernels(parse_precision(argv[2]));
    const Codec codec(model, kernels);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    const int frames = 87;
    std::vector<float> latent(frames * codec.latent_dim());
    for (auto & x : latent) x = normal(rng);
    const auto whole = codec.decode(latent);
    double worst = 0;
    auto compare = [&](int cursor, int n) {
        const int start = std::max(0, cursor - codec.reach());
        const int stop = std::min(frames, cursor + n + codec.reach());
        const auto piece = codec.decode(std::vector<float>(latent.begin() + start * codec.latent_dim(),
                                                           latent.begin() + stop * codec.latent_dim()),
                                        nullptr, cursor - start, n);
        if (piece.size() != (size_t) n * codec.hop()) return false;
        for (size_t i = 0; i < piece.size(); ++i) {
            const double delta = std::abs(piece[i] - whole[cursor * codec.hop() + i]);
            if (!std::isfinite(delta)) return false;
            worst = std::max(worst, delta);
        }
        return true;
    };
    const int first = avx2 ? 12 : 8;
    int cursor = 0;
    for (int n : {first, 2 * first, 48, frames - 3 * first - 48}) {
        if (!compare(cursor, n)) return 1;
        cursor += n;
    }
    // A continuation can have less than a full receptive field of history.
    // That history must affect the first sample but must never be emitted.
    for (int history : {1, 7, 8}) {
        if (!compare(history, 8)) return 1;
    }
    if (!compare(frames - 1, 1)) return 1;
    std::printf("Compared %zu samples, maximum absolute error %.9g\n", whole.size(), worst);
    return worst <= 1.0 / 32767 ? 0 : 1;
}
