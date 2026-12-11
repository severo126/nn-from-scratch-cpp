#include "linear.hpp"

#include <cmath>
#include <random>

Linear::Linear(int in_features, int out_features)
    : in_features(in_features),
      out_features(out_features),
      W(out_features, std::vector<double>(in_features, 0.0)),
      b(out_features),
      dW(out_features, std::vector<double>(in_features, 0.0)),
      db(out_features) {

    std::mt19937 gen(42);
    std::normal_distribution<double> dist(0, std::sqrt(1.0 / in_features));

    for (int i=0; i < out_features; ++i) {
        for (int j=0; j < in_features; ++j) {
            W[i][j] = dist(gen);
        }
    }
}

// ---- Batched forward ------------------------------------------------------
// Y = X W^T + b, computed row by row. Cache the ENTIRE batch so backward can
// reconstruct every sample's contribution to the weight gradients.
Matrix Linear::forward_batch(const Matrix& X) {
    X_cache = X;
    const std::size_t N = X.size();
    Matrix Y(N, std::vector<double>(out_features, 0.0));

    for (std::size_t n = 0; n < N; ++n) {
        for (int i = 0; i < out_features; ++i) {
            double sum = b[i];
            for (int j = 0; j < in_features; ++j) {
                sum += W[i][j] * X[n][j];
            }
            Y[n][i] = sum;
        }
    }
    return Y;
}

// ---- Batched backward -----------------------------------------------------
// Accumulate the weight/bias gradients over the whole batch (a SUM over
// samples), then hand back dL/dX for each sample. We do NOT divide by N here:
// the batched loss already scaled its gradient by 1/N (PyTorch reduction=mean),
// so summing the per-sample contributions reproduces the mean-loss gradient.
Matrix Linear::backward_batch(const Matrix& dL_dY) {
    const std::size_t N = dL_dY.size();
    Matrix dL_dX(N, std::vector<double>(in_features, 0.0));

    // Start this batch's gradient accumulation from zero.
    for (int i = 0; i < out_features; ++i) {
        db[i] = 0.0;
        for (int j = 0; j < in_features; ++j) dW[i][j] = 0.0;
    }

    for (std::size_t n = 0; n < N; ++n) {
        for (int i = 0; i < out_features; ++i) {
            db[i] += dL_dY[n][i];
            for (int j = 0; j < in_features; ++j) {
                dW[i][j]    += dL_dY[n][i] * X_cache[n][j];
                dL_dX[n][j] += dL_dY[n][i] * W[i][j];
            }
        }
    }
    return dL_dX;
}

// Hand the optimizer pointers to every weight/bias and its matching gradient
// slot. Order is deterministic (all of W, then b) and STABLE across steps -- the
// std::vector storage never reallocates during training -- so Adam's per-param
// moment buffers stay aligned to these entries. Weights get weight decay; biases
// do not (decay = false), the standard convention.
std::vector<ParamRef> Linear::parameters() {
    std::vector<ParamRef> params;
    params.reserve(static_cast<std::size_t>(out_features) * in_features + out_features);

    for (int i = 0; i < out_features; ++i)
        for (int j = 0; j < in_features; ++j)
            params.push_back(ParamRef{&W[i][j], &dW[i][j], /*decay=*/true});

    for (int i = 0; i < out_features; ++i)
        params.push_back(ParamRef{&b[i], &db[i], /*decay=*/false});

    return params;
}
