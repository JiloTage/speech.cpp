#pragma once

#include "dit.h"

#include <functional>
#include <memory>

namespace irodori {

// A model owns its packed weights and decoder scratch space. Calls on one engine are serialized.
class PackedCpu {
public:
    virtual ~PackedCpu() = default;
    virtual int first_frames() const = 0;
    virtual std::vector<float> sample(const Conditions &, std::vector<float>, int frames, const std::vector<float> & times,
                                      const std::function<bool(double)> & progress, bool held_opening) = 0;
    virtual std::vector<float> decode(const std::vector<float> & latent, int64_t begin, int64_t frames) = 0;
};

std::unique_ptr<PackedCpu> load_packed_cpu(const ModelFile & model, int threads, int margin);

}  // namespace irodori
