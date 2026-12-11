#include "loss.hpp"
#include "softmax.hpp"

double cross_entropy_loss_batch(const Matrix& logits,
                                const std::vector<int>& targets,
                                Matrix& dL_dz) {
    const std::size_t N = logits.size();
    dL_dz.assign(N, std::vector<double>());

    double total = 0.0;
    for (std::size_t n = 0; n < N; ++n) {
        std::vector<double> probs = softmax(logits[n]);
        const int target = targets[n];

        total += -std::log(std::max(probs[target], 1e-12));

        // Gradient of the MEAN loss: (probs - onehot) / N.
        dL_dz[n].assign(probs.size(), 0.0);
        for (std::size_t i = 0; i < probs.size(); ++i) {
            dL_dz[n][i] = (probs[i] - (static_cast<int>(i) == target ? 1.0 : 0.0)) / N;
        }
    }
    return total / N;
}
