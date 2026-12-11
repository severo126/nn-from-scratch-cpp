#ifndef LOSS_HPP
#define LOSS_HPP

#include <vector>
#include <cmath>
#include "layer.hpp"   // for the Matrix alias (N x C batched tensors)

// Batched cross-entropy (softmax + negative log-likelihood) over N samples.
// Returns the MEAN loss and fills dL_dz (N x C) with the gradient of that mean
// loss, i.e. already divided by N (PyTorch's reduction="mean"). Downstream
// layers therefore just SUM the per-sample gradients without re-averaging.
double cross_entropy_loss_batch(const Matrix& logits,
                                const std::vector<int>& targets,
                                Matrix& dL_dz);

#endif
