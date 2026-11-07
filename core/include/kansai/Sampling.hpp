#pragma once
#include "kansai/Tensor.hpp"

#include <cstdint>
#include <random>
#include <vector>

namespace kan {

struct SamplingParams {
    float temperature = 0.8f;      // <= 0: greedy (argmax)
    int top_k = 40;                // <= 0: off
    float top_p = 0.95f;           // >= 1: off
    float min_p = 0.0f;            // drop tokens with prob < min_p * max prob; 0: off
    float repetition_penalty = 1.0f;  // HF-style: logits of tokens already seen are divided (if > 0) / multiplied (if < 0)
};

// Picks the next token from a vocabulary-sized logits vector. A vocabulary
// is 32k-150k entries, so this runs in C++ (a partial selection for top-k,
// not a Python-level sort).
// A probability distribution over the candidates that survive the sampling filters.
struct Dist {
    std::vector<int32_t> ids;   // sorted by probability, descending
    std::vector<double> probs;  // sums to 1
};

class Sampler {
public:
    explicit Sampler(uint64_t seed) : rng_(seed) {}
    // The distribution `sample` would draw from (after repetition penalty, temperature, top-k, min-p
    // and top-p). Greedy (temperature <= 0) is the point mass on the argmax. Speculative decoding
    // needs the distribution itself, not just a draw, to decide whether to accept a drafted token.
    Dist distribution(const Tensor& logits, int64_t vocab, const SamplingParams& p, const std::vector<int64_t>& history);
    // One draw from an explicit distribution / one uniform number in [0, 1).
    int64_t draw(const Dist& d);
    double uniform();
    // `logits`: any tensor with vocab * k elements; the LAST `vocab` entries are used.
    int64_t sample(const Tensor& logits, int64_t vocab, const SamplingParams& p, const std::vector<int64_t>& history);

private:
    std::mt19937_64 rng_;
};

}  // namespace kan
