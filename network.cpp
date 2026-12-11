#include "network.hpp"

Matrix Network::forward_batch(const Matrix& X) {
    Matrix out = X;
    for (Layer* l : layers) {
        out = l->forward_batch(out);
    }
    return out;
}

void Network::backward_batch(const Matrix& dL_dY) {
    Matrix grad = dL_dY;
    std::size_t n = layers.size();

    for (std::size_t i = 0; i < n; ++i) {
        grad = layers[n - 1 - i]->backward_batch(grad);
    }
}

std::vector<ParamRef> Network::parameters() {
    std::vector<ParamRef> all;
    for (Layer* l : layers) {
        std::vector<ParamRef> p = l->parameters();
        all.insert(all.end(), p.begin(), p.end());
    }
    return all;
}

void Network::add(Layer* layer) {
    layers.push_back(layer);
}

Network::~Network() {
    for (Layer* l : layers) delete l;
}
