#ifndef METRICS_HPP
#define METRICS_HPP

#include <vector>

// ============================================================================
// METRICS  --  loss alone doesn't tell you if the model is any good. Track
// these on the VALIDATION set every epoch. For tabular classification:
//   * accuracy            (fraction correct)
//   * per-class precision/recall/F1 (crucial when classes are imbalanced)
//   * confusion matrix    (which classes get confused for which)
// ============================================================================

int argmax(const std::vector<double>& logits);  // predicted class

double accuracy(const std::vector<std::vector<double>>& logits_per_sample,
                const std::vector<int>& targets);

// rows = true class, cols = predicted class
std::vector<std::vector<int>> confusion_matrix(
    const std::vector<std::vector<double>>& logits_per_sample,
    const std::vector<int>& targets,
    int n_classes);

// ---- Per-class quality, all derived from the confusion matrix -------------
// Each returns one value per class (index c = class c). They take the confusion
// matrix directly so you compute it ONCE and reuse it for all three.
//   precision[c] = TP / (TP + FP)  -- of the ones we CALLED c, how many were c?
//   recall[c]    = TP / (TP + FN)  -- of the ACTUAL c's, how many did we catch?
//   f1[c]        = harmonic mean of precision[c] and recall[c]
std::vector<double> precision_per_class(const std::vector<std::vector<int>>& cm);
std::vector<double> recall_per_class(const std::vector<std::vector<int>>& cm);
std::vector<double> f1_per_class(const std::vector<std::vector<int>>& cm);

// Macro-average: the unweighted mean of a per-class vector (treats every class
// equally, regardless of how many samples it has -- the honest number to watch
// when classes are imbalanced). Feed it any of the three vectors above.
double macro_average(const std::vector<double>& per_class);

#endif
