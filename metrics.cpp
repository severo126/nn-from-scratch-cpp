#include "metrics.hpp"

#include <stdexcept>

// ============================================================================
// Definitions for the metrics scaffold declared in metrics.hpp.
//
// These never touch the network -- they only look at its OUTPUT (the logits it
// already produced) versus the TRUE labels. So they are pure, cheap functions
// you run on the validation set after each epoch to answer "is it any good?".
//
// A "logit" here is just a raw class score. argmax turns a row of scores into a
// single predicted class; softmax is unnecessary for that decision, because the
// largest logit is always the largest probability too.
// ============================================================================

// ---- argmax ---------------------------------------------------------------
// The predicted class = the index of the biggest score in the row.
// Walk once, remembering the best index seen so far.
int argmax(const std::vector<double>& logits) {
    if (logits.empty()) return -1;   // no classes -> no prediction

    int best = 0;
    for (std::size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[best]) best = static_cast<int>(i);
    }
    return best;
}

// ---- accuracy -------------------------------------------------------------
// The simplest metric: fraction of samples whose predicted class equals the
// true class. Good headline number, but blind to class imbalance -- if 95% of
// rows are class 0, always guessing 0 scores 0.95 while being useless. That is
// exactly why we ALSO compute per-class precision/recall/F1 below.
double accuracy(const std::vector<std::vector<double>>& logits_per_sample,
                const std::vector<int>& targets) {
    const std::size_t N = logits_per_sample.size();
    if (N != targets.size()) {
        throw std::runtime_error("accuracy: logits and targets have different lengths");
    }
    if (N == 0) return 0.0;   // nothing to score

    std::size_t correct = 0;
    for (std::size_t n = 0; n < N; ++n) {
        if (argmax(logits_per_sample[n]) == targets[n]) ++correct;
    }
    return static_cast<double>(correct) / static_cast<double>(N);
}

// ---- confusion matrix -----------------------------------------------------
// A n_classes x n_classes grid: cm[true][pred] counts how often a sample whose
// REAL class is `true` got PREDICTED as `pred`. The diagonal (true == pred) is
// the correct calls; everything off the diagonal is a specific kind of mistake,
// which tells you WHICH classes the model confuses for which.
std::vector<std::vector<int>> confusion_matrix(
    const std::vector<std::vector<double>>& logits_per_sample,
    const std::vector<int>& targets,
    int n_classes) {
    const std::size_t N = logits_per_sample.size();
    if (N != targets.size()) {
        throw std::runtime_error("confusion_matrix: logits and targets have different lengths");
    }

    // Start with an all-zeros grid, then add 1 to a cell per sample.
    std::vector<std::vector<int>> cm(n_classes, std::vector<int>(n_classes, 0));

    for (std::size_t n = 0; n < N; ++n) {
        const int t = targets[n];
        const int p = argmax(logits_per_sample[n]);
        // Ignore anything out of range rather than crashing (e.g. a stray label,
        // or argmax returning -1 on an empty row).
        if (t < 0 || t >= n_classes || p < 0 || p >= n_classes) continue;
        ++cm[t][p];
    }
    return cm;
}

// ============================================================================
// Per-class metrics, all read straight off the confusion matrix.
//
// For a fixed class c, split every sample into four buckets:
//   TP (true positive)  = cm[c][c]                 -- was c, called c
//   FP (false positive) = sum over rows r!=c of cm[r][c]  -- wasn't c, called c
//   FN (false negative) = sum over cols k!=c of cm[c][k]  -- was c, missed it
// i.e. FP is "the rest of column c", FN is "the rest of row c".
// ============================================================================

std::vector<double> precision_per_class(const std::vector<std::vector<int>>& cm) {
    const std::size_t C = cm.size();
    std::vector<double> precision(C, 0.0);

    for (std::size_t c = 0; c < C; ++c) {
        const int tp = cm[c][c];

        // FP = everything predicted as c that wasn't actually c = column c minus
        // the diagonal. So "predicted c total" = the whole of column c.
        int predicted_c = 0;
        for (std::size_t r = 0; r < C; ++r) predicted_c += cm[r][c];

        // TP / (TP + FP) == TP / predicted_c. Guard the "never predicted c" case:
        // with no predictions, precision is undefined -> report 0.0 by convention.
        precision[c] = (predicted_c > 0)
                           ? static_cast<double>(tp) / static_cast<double>(predicted_c)
                           : 0.0;
    }
    return precision;
}

std::vector<double> recall_per_class(const std::vector<std::vector<int>>& cm) {
    const std::size_t C = cm.size();
    std::vector<double> recall(C, 0.0);

    for (std::size_t c = 0; c < C; ++c) {
        const int tp = cm[c][c];

        // FN = everything that was really c but got called something else = row c
        // minus the diagonal. So "actual c total" = the whole of row c.
        int actual_c = 0;
        for (std::size_t k = 0; k < C; ++k) actual_c += cm[c][k];

        // TP / (TP + FN) == TP / actual_c. Guard the "class never appears" case.
        recall[c] = (actual_c > 0)
                        ? static_cast<double>(tp) / static_cast<double>(actual_c)
                        : 0.0;
    }
    return recall;
}

std::vector<double> f1_per_class(const std::vector<std::vector<int>>& cm) {
    // F1 balances precision and recall via their HARMONIC mean, which stays low
    // unless BOTH are high (a plain average would let a great-precision/terrible
    // -recall class look fine). Compute both, then combine class by class.
    const std::vector<double> precision = precision_per_class(cm);
    const std::vector<double> recall    = recall_per_class(cm);

    const std::size_t C = cm.size();
    std::vector<double> f1(C, 0.0);
    for (std::size_t c = 0; c < C; ++c) {
        const double p = precision[c];
        const double r = recall[c];
        // 2pr / (p + r). If both are 0 the class is hopeless -> F1 = 0 (and this
        // also dodges a 0/0 division).
        f1[c] = (p + r > 0.0) ? (2.0 * p * r) / (p + r) : 0.0;
    }
    return f1;
}

// ---- macro average --------------------------------------------------------
// Plain mean over classes: every class counts once, no matter its sample count.
double macro_average(const std::vector<double>& per_class) {
    if (per_class.empty()) return 0.0;

    double sum = 0.0;
    for (double v : per_class) sum += v;
    return sum / static_cast<double>(per_class.size());
}
