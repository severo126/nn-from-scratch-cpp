#ifndef REGULARIZATION_HPP
#define REGULARIZATION_HPP

#include <vector>
#include "layer.hpp"

// ============================================================================
// REGULARIZATION LAYERS  --  what keeps a real model from memorizing the
// training set (overfitting). These plug straight into your Network as Layers.
//
// For TABULAR/numeric data the two that matter most:
//   * BatchNorm  -> stabilizes & speeds up training (normalize activations)
//   * Dropout    -> randomly zeroes activations during training only
// Both must know whether we are in "train" or "eval" mode (behavior differs),
// and both operate on the batched path: BatchNorm normalizes each feature ACROSS
// the samples in a mini-batch, and eval-time behavior (BatchNorm running stats,
// Dropout off) is selected by the Mode flag inside forward_batch.
// ============================================================================

// A global-ish switch every stochastic layer checks. Real frameworks call this
// model.train() / model.eval(). Keep it simple: a flag you flip before eval.
struct Mode { static bool training; };  // define once in a .cpp

// ---- Dropout --------------------------------------------------------------
struct Dropout : Layer {
    double p;                    // probability of dropping a unit (e.g. 0.5)
    Matrix mask_batch;           // one mask row per sample, cached for backward

    explicit Dropout(double p = 0.5) : p(p) {}

    Matrix forward_batch(const Matrix& X) override;
    Matrix backward_batch(const Matrix& dL_dY) override;
};

// ---- BatchNorm (1D, for feature vectors) ----------------------------------
struct BatchNorm1d : Layer {
    int dim;
    double eps = 1e-5;
    double momentum = 0.1;

    std::vector<double> gamma, beta;              // learnable scale & shift
    std::vector<double> dgamma, dbeta;            // their gradients
    std::vector<double> running_mean, running_var; // used at eval time

    // Caches populated by the training forward pass and consumed by backward.
    Matrix              xhat_cache;   // N x dim: the normalized inputs
    std::vector<double> std_cache;    // per-feature sqrt(batch_var + eps)

    explicit BatchNorm1d(int dim);

    Matrix forward_batch(const Matrix& X) override;
    Matrix backward_batch(const Matrix& dL_dY) override;

    std::vector<ParamRef> parameters() override;
};

#endif
