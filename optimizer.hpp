#ifndef OPTIMIZER_HPP
#define OPTIMIZER_HPP

#include <vector>

// ============================================================================
// OPTIMIZER  --  the #1 upgrade from "toy" to "real" training.
//
// The professional pattern is to DECOUPLE the optimizer from the layer: the
// layer only computes gradients, the optimizer decides how to step. A layer
// hands the optimizer a flat list of (parameter, gradient) pointers via
// parameters(), and the optimizer applies its update rule to each.
//
// This project uses ONE optimizer -- Adam/AdamW, the default for tabular data
// and transformers -- so that is the only one defined here. (Plain SGD and a
// polymorphic Optimizer base were removed as unused; if you ever add a second
// optimizer, reintroduce a small base class then.)
// ============================================================================

// A flat view of one parameter tensor and its gradient, so the optimizer does
// not need to know whether it came from a weight matrix or a bias vector.
struct ParamRef {
    double* value;  // pointer to the live parameter
    double* grad;   // pointer to its accumulated gradient

    // Whether weight decay (AdamW / L2) should hit this parameter. The pro
    // convention is to decay ONLY the weight matrices -- never biases, and never
    // BatchNorm's gamma/beta. Decaying a bias or a normalization scale just
    // fights the model for no regularization benefit. Layers set this false for
    // those params. (This is a real detail PyTorch users configure by hand.)
    bool decay = true;
};

// ---- Adam / AdamW  (the real-world default) -------------------------------
// Keeps two running averages PER PARAMETER: the mean of the gradient (1st
// moment) and the mean of the squared gradient (2nd moment). The step scales
// each parameter's update by its own gradient history, which is what makes Adam
// robust to an un-tuned learning rate.
struct Adam {
    double lr;
    double beta1;        // decay for the 1st moment (mean of gradient)
    double beta2;        // decay for the 2nd moment (variance of gradient)
    double eps;          // numerical safety in the denominator
    double weight_decay; // set > 0 to get AdamW (decoupled L2 regularization)

    std::vector<double> m;  // 1st moment per parameter (same order as params)
    std::vector<double> v;  // 2nd moment per parameter
    long t = 0;             // timestep, for bias correction

    Adam(double lr = 1e-3, double beta1 = 0.9, double beta2 = 0.999,
         double eps = 1e-8, double weight_decay = 0.0)
        : lr(lr), beta1(beta1), beta2(beta2), eps(eps), weight_decay(weight_decay) {}

    // Apply one update step to every registered parameter.
    void step(const std::vector<ParamRef>& params);
};

// ============================================================================
// GRADIENT CLIPPING  --  a global-norm clip, the standard safety rail against
// exploding gradients (a single huge batch can otherwise blow the weights up to
// NaN in one step). Compute the L2 norm of ALL gradients stacked together; if it
// exceeds max_norm, scale every gradient down by the same factor so the overall
// norm becomes exactly max_norm. Direction is preserved, only the length is
// capped. Call this AFTER backward and BEFORE optimizer.step(). Returns the
// pre-clip norm so you can log it.
// ============================================================================
double clip_grad_norm(const std::vector<ParamRef>& params, double max_norm);

// ============================================================================
// LEARNING-RATE SCHEDULE  --  warmup then cosine decay, the schedule used by
// essentially every modern trainer. Free accuracy, universally applied:
//   * Warmup: ramp the LR linearly from 0 up to base_lr over the first
//     `warmup_steps` steps. Early on the moment estimates are garbage; a big
//     step here can wreck training, so we ease in.
//   * Cosine decay: after warmup, glide from base_lr down to min_lr following a
//     half cosine curve. Large steps early (fast progress), tiny steps late
//     (fine polishing) -- which is exactly what you want.
// `step` and `total_steps` are counted in OPTIMIZER STEPS (i.e. batches), not
// epochs. Call it each step and assign the result to optimizer.lr.
// ============================================================================
double warmup_cosine_lr(long step, long warmup_steps, long total_steps,
                        double base_lr, double min_lr = 0.0);

#endif
