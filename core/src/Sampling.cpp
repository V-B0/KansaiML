#include "kansai/Sampling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace kan {

Dist Sampler::distribution(const Tensor& logits_t, int64_t vocab, const SamplingParams& p,
                           const std::vector<int64_t>& history) {
    if (logits_t.dtype() != DType::Float32) throw std::runtime_error("sample: logits must be float32");
    if (vocab <= 0 || logits_t.numel() < vocab) throw std::runtime_error("sample: logits smaller than the vocabulary");
    std::vector<float> logits(logits_t.data_ptr() + (logits_t.numel() - vocab), logits_t.data_ptr() + logits_t.numel());

    if (p.repetition_penalty != 1.0f) {
        std::unordered_set<int64_t> seen(history.begin(), history.end());
        for (int64_t id : seen) {
            if (id < 0 || id >= vocab) continue;
            float& l = logits[id];
            l = l > 0 ? l / p.repetition_penalty : l * p.repetition_penalty;
        }
    }

    // Candidates sorted by logit, descending; only as many as top-k keeps.
    std::vector<int32_t> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0);
    auto by_logit = [&](int32_t a, int32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
    size_t keep = static_cast<size_t>(vocab);
    if (p.top_k > 0 && static_cast<size_t>(p.top_k) < keep) keep = static_cast<size_t>(p.top_k);
    if (p.temperature <= 0.0f) keep = 1;
    std::partial_sort(idx.begin(), idx.begin() + keep, idx.end(), by_logit);
    idx.resize(keep);
    if (p.temperature <= 0.0f) return Dist{{idx[0]}, {1.0}};

    // Softmax at temperature over the kept candidates (numerically stable).
    std::vector<double> prob(keep);
    double mx = logits[idx[0]], sum = 0.0;
    for (size_t i = 0; i < keep; ++i) { prob[i] = std::exp((logits[idx[i]] - mx) / p.temperature); sum += prob[i]; }
    for (double& v : prob) v /= sum;

    size_t n = keep;
    if (p.min_p > 0.0f) {
        double floor = p.min_p * prob[0];
        while (n > 1 && prob[n - 1] < floor) --n;
    }
    if (p.top_p < 1.0f) {
        double cum = 0.0;
        size_t m = 0;
        while (m < n) { cum += prob[m]; ++m; if (cum >= p.top_p) break; }
        n = std::max<size_t>(m, 1);
    }

    Dist d;
    d.ids.assign(idx.begin(), idx.begin() + n);
    d.probs.assign(prob.begin(), prob.begin() + n);
    double total = 0.0;
    for (double v : d.probs) total += v;
    for (double& v : d.probs) v /= total;
    return d;
}

double Sampler::uniform() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng_); }

int64_t Sampler::draw(const Dist& d) {
    if (d.ids.size() == 1) return d.ids[0];
    double r = uniform();
    for (size_t i = 0; i < d.ids.size(); ++i) {
        r -= d.probs[i];
        if (r <= 0.0) return d.ids[i];
    }
    return d.ids.back();
}

int64_t Sampler::sample(const Tensor& logits, int64_t vocab, const SamplingParams& p, const std::vector<int64_t>& history) {
    return draw(distribution(logits, vocab, p, history));
}

}  // namespace kan
