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
    int cursor = 0;
    double worst = 0;
    const int first = avx2 ? 14 : 8;
    for (int n : {first, 32 - first, 48, 7}) {
        const int start = std::max(0, cursor - codec.reach());
        const int stop = std::min(frames, cursor + n + codec.reach());
        const auto piece = codec.decode(std::vector<float>(latent.begin() + start * codec.latent_dim(),
                                                           latent.begin() + stop * codec.latent_dim()),
                                        nullptr, cursor - start, n);
        if (piece.size() != (size_t) n * codec.hop()) return 1;
        for (size_t i = 0; i < piece.size(); ++i) {
            const double delta = std::abs(piece[i] - whole[cursor * codec.hop() + i]);
            if (!std::isfinite(delta)) return 1;
            worst = std::max(worst, delta);
        }
        cursor += n;
    }
    std::printf("Compared %zu samples, maximum absolute error %.9g\n", whole.size(), worst);
    return worst <= 1.0 / 32767 ? 0 : 1;
}
