#include "softmax.hpp"

#include <algorithm>
#include <cmath>

// Reference implementation (numerically stable). Study it, then feel free to
// replace with your own from practice/ -- the max-subtraction trick is the part
// that makes it "professional": without it, exp() overflows on large logits.
std::vector<double> softmax(const std::vector<double>& logits) {
    std::vector<double> out(logits.size());
    const double m = *std::max_element(logits.begin(), logits.end());

    double sum = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        out[i] = std::exp(logits[i] - m);
        sum += out[i];
    }
    for (double& v : out) v /= sum;
    return out;
}
