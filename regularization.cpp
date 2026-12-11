#include "regularization.hpp"

#include <cmath>
#include <random>

// ============================================================================
// Definitions for the regularization layers declared in regularization.hpp.
// Everything runs on the batched path (N x dim): BatchNorm normalizes each
// feature using the mean/variance computed ACROSS the samples in the batch, and
// Dropout draws an independent mask per sample.
// ============================================================================

// ---- The global train/eval switch -----------------------------------------
// A static member needs exactly ONE definition in a .cpp, and this is it.
// Default to training mode; flip `Mode::training = false;` before evaluation.
bool Mode::training = true;

// One shared RNG for the stochastic layers. Seeded fixed (like linear.cpp) so
// runs are reproducible while you debug; change/seed it however you like later.
static std::mt19937& rng() {
    static std::mt19937 gen(42);
    return gen;
}

// ============================================================================
// Dropout
// ============================================================================
// Idea: during training, randomly zero each unit with probability p. This stops
// the network from leaning on any single feature (co-adaptation). At eval time
// we want the *expected* activation to match, so we use "inverted dropout":
// scale the KEPT units by 1/(1-p) during training, and do nothing at eval.
// Every sample gets its OWN independent mask (that is what real dropout does).
Matrix Dropout::forward_batch(const Matrix& X) {
    const std::size_t N = X.size();
    Matrix Y(N);

    if (!Mode::training) {
        return X;   // EVAL: pass the batch through untouched.
    }

    mask_batch.assign(N, std::vector<double>());
    std::bernoulli_distribution keep(1.0 - p);
    for (std::size_t n = 0; n < N; ++n) {
        const std::size_t d = X[n].size();
        mask_batch[n].assign(d, 0.0);
        Y[n].assign(d, 0.0);
        for (std::size_t i = 0; i < d; ++i) {
            int keep_i = keep(rng());
            mask_batch[n][i] = keep_i ? (1.0 / (1.0 - p)) : 0.0;  // store the scale
            Y[n][i] = mask_batch[n][i] * X[n][i];
        }
    }
    return Y;
}

// The mask (including the 1/(1-p) scale) is a constant multiplier for this pass,
// so the gradient just flows through the same mask.
Matrix Dropout::backward_batch(const Matrix& dL_dY) {
    Matrix dL_dX(dL_dY.size());

    for (std::size_t n = 0; n < dL_dY.size(); ++n) {
        const std::size_t d = dL_dY[n].size();
        dL_dX[n].assign(d, 0.0);
        for (std::size_t i = 0; i < d; ++i) {
            dL_dX[n][i] = mask_batch[n][i] * dL_dY[n][i];
        }
    }
    return dL_dX;
}

// ============================================================================
// BatchNorm1d
// ============================================================================
BatchNorm1d::BatchNorm1d(int dim)
    : dim(dim),
      gamma(dim, 1.0),          // start as identity scale
      beta(dim, 0.0),           // and zero shift
      dgamma(dim, 0.0),
      dbeta(dim, 0.0),
      running_mean(dim, 0.0),
      running_var(dim, 1.0),
      std_cache(dim, 1.0) {}

// ---- Batched forward: the REAL BatchNorm ----------------------------------
// TRAIN: for each feature column j, compute the mean and variance ACROSS the N
// samples in the batch, normalize, then scale/shift with the learnable
// gamma/beta -- and update the running stats for eval.
// EVAL: normalize with the frozen running stats instead of this batch's stats.
Matrix BatchNorm1d::forward_batch(const Matrix& X) {
    const std::size_t N = X.size();
    Matrix Y(N, std::vector<double>(dim, 0.0));

    if (Mode::training) {
        std::vector<double> mean(dim, 0.0), var(dim, 0.0);

        // 1) per-feature mean over the batch
        for (std::size_t n = 0; n < N; ++n)
            for (int j = 0; j < dim; ++j) mean[j] += X[n][j];
        for (int j = 0; j < dim; ++j) mean[j] /= N;

        // 2) per-feature (biased) variance over the batch
        for (std::size_t n = 0; n < N; ++n)
            for (int j = 0; j < dim; ++j) {
                double d = X[n][j] - mean[j];
                var[j] += d * d;
            }
        for (int j = 0; j < dim; ++j) var[j] /= N;

        // 3) normalize, then scale & shift. Cache x_hat and std for backward.
        xhat_cache.assign(N, std::vector<double>(dim, 0.0));
        for (int j = 0; j < dim; ++j) std_cache[j] = std::sqrt(var[j] + eps);

        for (std::size_t n = 0; n < N; ++n)
            for (int j = 0; j < dim; ++j) {
                double xhat = (X[n][j] - mean[j]) / std_cache[j];
                xhat_cache[n][j] = xhat;
                Y[n][j] = gamma[j] * xhat + beta[j];
            }

        // 4) update the running stats used at eval time (PyTorch convention:
        //    running = (1 - momentum) * running + momentum * batch_stat).
        for (int j = 0; j < dim; ++j) {
            running_mean[j] = (1.0 - momentum) * running_mean[j] + momentum * mean[j];
            running_var[j]  = (1.0 - momentum) * running_var[j]  + momentum * var[j];
        }
    } else {
        // EVAL: normalize every row with the frozen running stats.
        for (std::size_t n = 0; n < N; ++n)
            for (int j = 0; j < dim; ++j) {
                double xhat = (X[n][j] - running_mean[j]) / std::sqrt(running_var[j] + eps);
                Y[n][j] = gamma[j] * xhat + beta[j];
            }
    }

    return Y;
}

// ---- Batched backward -----------------------------------------------------
// Because mean and variance depend on every sample in the batch, the gradient
// for one sample couples to all the others. Standard closed form, applied per
// feature column j over the N samples:
//   dxhat_n  = dL_dy_n * gamma
//   dL_dx_n  = (1 / (N * std)) * ( N * dxhat_n
//                                  - sum_k dxhat_k
//                                  - xhat_n * sum_k (dxhat_k * xhat_k) )
Matrix BatchNorm1d::backward_batch(const Matrix& dL_dY) {
    const std::size_t N = dL_dY.size();
    Matrix dL_dX(N, std::vector<double>(dim, 0.0));

    // Fresh gradient accumulation for this batch.
    for (int j = 0; j < dim; ++j) { dgamma[j] = 0.0; dbeta[j] = 0.0; }

    for (int j = 0; j < dim; ++j) {
        // Per-feature reductions across the batch.
        double sum_dxhat = 0.0;         // sum_k dxhat_k
        double sum_dxhat_xhat = 0.0;    // sum_k dxhat_k * xhat_k
        for (std::size_t n = 0; n < N; ++n) {
            double xhat  = xhat_cache[n][j];
            double dxhat = dL_dY[n][j] * gamma[j];

            dbeta[j]  += dL_dY[n][j];
            dgamma[j] += dL_dY[n][j] * xhat;

            sum_dxhat      += dxhat;
            sum_dxhat_xhat += dxhat * xhat;
        }

        double inv = 1.0 / (static_cast<double>(N) * std_cache[j]);
        for (std::size_t n = 0; n < N; ++n) {
            double xhat  = xhat_cache[n][j];
            double dxhat = dL_dY[n][j] * gamma[j];
            dL_dX[n][j] = inv * (static_cast<double>(N) * dxhat
                                 - sum_dxhat
                                 - xhat * sum_dxhat_xhat);
        }
    }

    return dL_dX;
}

// Expose gamma/beta to the optimizer. Neither gets weight decay (decay = false):
// gamma is a normalization SCALE and beta a SHIFT -- decaying them toward zero
// would sabotage the normalization, not regularize it. running_mean/running_var
// are left out on purpose: those are STATISTICS accumulated in the forward pass,
// not gradient-trained parameters.
std::vector<ParamRef> BatchNorm1d::parameters() {
    std::vector<ParamRef> params;
    params.reserve(2 * static_cast<std::size_t>(dim));

    for (int j = 0; j < dim; ++j)
        params.push_back(ParamRef{&gamma[j], &dgamma[j], /*decay=*/false});
    for (int j = 0; j < dim; ++j)
        params.push_back(ParamRef{&beta[j], &dbeta[j], /*decay=*/false});

    return params;
}
