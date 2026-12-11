#ifndef LINEAR_HPP
#define LINEAR_HPP

#include <vector>
#include "layer.hpp"

struct Linear : Layer {
    int in_features;
    int out_features;

    std::vector<std::vector<double>> W;
    std::vector<double> b;

    std::vector<std::vector<double>> dW;
    std::vector<double> db;

    Matrix X_cache;   // the whole input mini-batch, cached for the backward pass

    Linear(int in_features, int out_features);

    Matrix forward_batch(const Matrix& X) override;
    Matrix backward_batch(const Matrix& dL_dY) override;

    std::vector<ParamRef> parameters() override;
};

#endif
