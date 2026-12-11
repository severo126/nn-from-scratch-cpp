#ifndef RELU_HPP
#define RELU_HPP

#include "layer.hpp"

struct relu : Layer {
    Matrix X_cache;   // remembers which entries were > 0, for the backward pass

    Matrix forward_batch(const Matrix& X) override;
    Matrix backward_batch(const Matrix& dL_dY) override;

    virtual ~relu() = default;
};

#endif
