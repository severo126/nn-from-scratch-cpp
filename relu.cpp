#include "relu.hpp"

// ReLU is elementwise, so batching is just "do it for every entry" -- but we
// still cache the full batch so each row's backward uses its OWN inputs.
Matrix relu::forward_batch(const Matrix& X) {
    X_cache = X;
    Matrix Y(X.size());

    for (std::size_t n = 0; n < X.size(); ++n) {
        Y[n].assign(X[n].size(), 0.0);
        for (std::size_t i = 0; i < X[n].size(); ++i) {
            Y[n][i] = (X[n][i] > 0.0 ? X[n][i] : 0.0);
        }
    }
    return Y;
}

Matrix relu::backward_batch(const Matrix& dL_dY) {
    Matrix dL_dX(dL_dY.size());

    for (std::size_t n = 0; n < dL_dY.size(); ++n) {
        dL_dX[n].assign(dL_dY[n].size(), 0.0);
        for (std::size_t i = 0; i < dL_dY[n].size(); ++i) {
            dL_dX[n][i] = (X_cache[n][i] > 0.0 ? dL_dY[n][i] : 0.0);
        }
    }
    return dL_dX;
}
