#pragma once

#include <algorithm>

#include "codec.h"

namespace irodori {

/** Sizes the packed decoder's windows without counting the history used as convolution input. */
struct PackedWindows {
    WindowRule rule;

    PackedWindows(WindowRule base, int first) : rule(base) {
        rule.first = first;
        rule.floor = std::min(rule.floor, 2 * rule.first);
    }

    int next(const DecodeProgress & p) const {
        // One quick decode can underestimate the cost of the next. Grow the
        // window only as playable audio accumulates, up to the normal ceiling.
        return (int) std::min<int64_t>(next_window(rule, p), p.frames_done + rule.first);
    }
};

}  // namespace irodori
