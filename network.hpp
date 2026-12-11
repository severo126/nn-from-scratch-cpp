#ifndef NETWORK_HPP
#define NETWORK_HPP

#include "layer.hpp"
#include <vector>

struct Network {
    std::vector<Layer*> layers;

    void add(Layer*);

    // Push a whole mini-batch (N x features) forward through the stack, and
    // propagate the loss gradient back through it. This is the only data path.
    Matrix forward_batch(const Matrix& X);
    void backward_batch(const Matrix& dL_dY);

    // Gather every layer's trainable parameters into one flat list for the
    // Optimizer. Collect this ONCE before the training loop and reuse it: the
    // pointers stay valid for the net's lifetime, and Adam's moment buffers rely
    // on the order never changing.
    std::vector<ParamRef> parameters();

    ~Network();
};

#endif
