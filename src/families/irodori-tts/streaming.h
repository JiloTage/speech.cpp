#pragma once

#include <algorithm>
#include <utility>

#include "codec.h"

namespace irodori {

/** Sizes the packed decoder's windows without counting the history used as convolution input. */
struct PackedWindows {
    WindowRule rule;
    bool hold;

    PackedWindows(WindowRule base, int first, int64_t audible, int following, int steps) : rule(base) {
        // A short lead may run out before the next sentence's first window.
        // Buffer at most one normal decoder window, only at the start of a reply.
        constexpr int short_lead = 20;  // 0.8 s at 25 frames/s.
        // Allow a pause at the sentence boundary. On Modal AVX2 with four steps,
        // a 0.68 s opening covered most of the wait for up to 7.64 s of speech.
        // A 14.36 s continuation left up to 0.78 s of extra silence.
        const bool immediate = steps <= 4 && audible >= 17 && following <= 200;  // 8 s at 25 frames/s.
        hold = !immediate && following > 0 && (audible <= short_lead || (audible <= rule.ceiling && following > 4 * audible));
        rule.first = hold && audible <= short_lead ? (int) audible : first;
        rule.floor = std::min(rule.floor, 2 * rule.first);
    }

    int next(const DecodeProgress & p) const {
        // One quick decode can underestimate the cost of the next. Grow the
        // window only as playable audio accumulates, up to the normal ceiling.
        return (int) std::min<int64_t>(next_window(rule, p), p.frames_done + rule.first);
    }
};

/** Delivers one request in order, optionally holding its opening while the next sentence is sampled. */
class Playback {
public:
    Playback(AudioSink sink, int rate) : sink_(std::move(sink)), rate_(rate) {}

    void hold(const float * data, size_t n) { opening_.insert(opening_.end(), data, data + n); }
    bool holding() const { return !opening_.empty(); }

    /** Releases the opening once it can cover the remaining sampling steps and a decoder window.
     * The first sentence's decoder time includes the fixed cost of starting the decoder. */
    bool advance(double done, double elapsed, double decode, double margin) {
        if (opening_.empty() || done <= 0) return true;
        const double remaining = elapsed * (1 - done) / done;
        if (remaining + decode + margin > (double) opening_.size() / rate_) return true;
        return flush();
    }

    bool send(const float * data, size_t n) { return flush() && sink_(data, n); }

private:
    bool flush() {
        if (opening_.empty()) return true;
        const bool ok = sink_(opening_.data(), opening_.size());
        opening_.clear();
        return ok;
    }

    AudioSink sink_;
    int rate_;
    std::vector<float> opening_;
};

}  // namespace irodori
