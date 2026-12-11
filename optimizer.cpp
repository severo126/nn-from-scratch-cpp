#include "optimizer.hpp"

#include <algorithm>  // std::max
#include <cmath>

// ============================================================================
// Definitions for the optimizer declared in optimizer.hpp: the Adam/AdamW step,
// global-norm gradient clipping, and the warmup-cosine learning-rate schedule.
// ============================================================================

// ---- Adam / AdamW ---------------------------------------------------------
void Adam::step(const std::vector<ParamRef>& params) {
    // Lazily size the 1st- and 2nd-moment buffers to match the parameters.
    if (m.size() != params.size()) {
        m.assign(params.size(), 0.0);
        v.assign(params.size(), 0.0);
    }

    t += 1;  // global timestep, shared across all parameters this step

    for (std::size_t i = 0; i < params.size(); ++i) {
        double g = *params[i].grad;

        // 1st moment = running mean of the gradient (momentum-like).
        m[i] = beta1 * m[i] + (1 - beta1) * g;
        // 2nd moment = running mean of the SQUARED gradient (per-parameter scale).
        v[i] = beta2 * v[i] + (1 - beta2) * g * g;

        // Bias correction: m and v start at 0, so early estimates are biased
        // toward 0. Dividing by (1 - beta^t) undoes that; the correction fades
        // as t grows and beta^t -> 0.
        double m_hat = m[i] / (1 - std::pow(beta1, t));
        double v_hat = v[i] / (1 - std::pow(beta2, t));

        // The Adam step: scale each parameter's update by its own gradient
        // history. Dividing by sqrt(v_hat) means noisy/large-gradient params
        // take smaller steps and quiet ones take larger steps -- the adaptive
        // learning rate that makes Adam robust to un-tuned LRs.
        double val = *params[i].value;
        val -= lr * m_hat / (std::sqrt(v_hat) + eps);

        // AdamW: DECOUPLED weight decay. Note it is applied to the parameter
        // directly (val), NOT folded into the gradient g above -- that decoupling
        // is the whole point of AdamW vs. plain "Adam + L2", and it generalizes
        // better. Skipped for biases / norm params (see ParamRef::decay).
        if (weight_decay > 0.0 && params[i].decay) {
            val -= lr * weight_decay * val;
        }

        *params[i].value = val;
    }
}

// ---- Gradient clipping (global L2 norm) -----------------------------------
double clip_grad_norm(const std::vector<ParamRef>& params, double max_norm) {
    // 1) total norm = sqrt( sum of every gradient squared ), across ALL params.
    double sum_sq = 0.0;
    for (const ParamRef& p : params) {
        const double g = *p.grad;
        sum_sq += g * g;
    }
    const double total_norm = std::sqrt(sum_sq);

    // 2) if we're over budget, scale every gradient by the same factor so the
    //    combined norm lands exactly on max_norm (direction unchanged).
    if (total_norm > max_norm && total_norm > 0.0) {
        const double scale = max_norm / total_norm;
        for (const ParamRef& p : params) {
            *p.grad *= scale;
        }
    }
    return total_norm;  // report the pre-clip norm for logging
}

// ---- Warmup + cosine learning-rate schedule -------------------------------
double warmup_cosine_lr(long step, long warmup_steps, long total_steps,
                        double base_lr, double min_lr) {
    // Phase 1 -- linear warmup: 0 -> base_lr over the first `warmup_steps`.
    if (warmup_steps > 0 && step < warmup_steps) {
        return base_lr * (static_cast<double>(step) / static_cast<double>(warmup_steps));
    }

    // Phase 2 -- cosine decay: base_lr -> min_lr over the remaining steps.
    const long decay_steps = std::max(1L, total_steps - warmup_steps);
    double progress = static_cast<double>(step - warmup_steps) / static_cast<double>(decay_steps);
    if (progress > 1.0) progress = 1.0;   // clamp past the end -> hold at min_lr

    const double kPi = 3.14159265358979323846;
    const double cosine = 0.5 * (1.0 + std::cos(kPi * progress));  // 1 -> 0
    return min_lr + (base_lr - min_lr) * cosine;
}
