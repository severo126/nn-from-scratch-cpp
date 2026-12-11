#ifndef LAYER_HPP
#define LAYER_HPP

#include <vector>
#include "optimizer.hpp"   // ParamRef -- how a layer exposes its params to the optimizer

// A "batch" is a matrix whose ROWS are samples and COLUMNS are features.
// This is the shape real frameworks push through the network (N x features), and
// -- by design -- the ONLY shape this network uses. There is no per-sample path:
// every layer forwards and backwards a whole mini-batch at once.
using Matrix = std::vector<std::vector<double>>;

struct Layer {
    // The batched interface, and the only interface. Every concrete layer must
    // implement both. Anything that needs to remember inputs for the backward
    // pass caches the whole batch itself (see Linear::X_cache, relu::X_cache).
    virtual Matrix forward_batch(const Matrix& X) = 0;
    virtual Matrix backward_batch(const Matrix& dL_dY) = 0;

    // Expose this layer's trainable parameters (value+grad pointers) so the
    // external Optimizer can step them -- the professional decoupling described
    // in optimizer.hpp. A layer with NO learnable params (ReLU, Dropout) keeps
    // the default empty list; Linear and BatchNorm override it. Parameter
    // updates happen ONLY through the optimizer, never inside the layer.
    virtual std::vector<ParamRef> parameters() { return {}; }

    virtual ~Layer() = default;
};

#endif
