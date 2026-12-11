#include "dataset.hpp"

#include <fstream>    // std::ifstream  -- reads a file
#include <sstream>    // std::istringstream -- splits one line into pieces
#include <string>     // std::getline, std::stod
#include <stdexcept>  // std::runtime_error
#include <cmath>      // std::sqrt
#include <algorithm>  // std::shuffle, std::min
#include <iostream>                                                                                                       

// ============================================================================
// from_csv -- read a numeric CSV into X (features) and y (integer labels).
//
// How file reading works in C++ (three nested ideas):
//   1. std::ifstream   opens the file as a stream of characters.
//   2. std::getline(file, line)      pulls ONE line of text at a time.
//   3. std::istringstream + getline(ss, cell, ',')  splits a line on commas.
//
// Assumes: every row is comma-separated numbers, no header row, one column is
// the integer class label. label_col = -1 means "the last column".
//
// NOTE: return type is `Dataset`, and there is NO `= -1` here -- the default
// argument lives only in dataset.hpp.
// ============================================================================
Dataset Dataset::from_csv(const std::string& path, int label_col) {
    Dataset d;

    // 1) Open the file. std::ifstream = "input file stream".
    std::ifstream file(path);
    if (!file.is_open()) {
        // If the path is wrong, fail loudly instead of returning empty data.
        throw std::runtime_error("from_csv: could not open file: " + path);
    }

    std::string line;
    // 2) getline returns false at end-of-file, so this walks every line.
    while (std::getline(file, line)) {
        if (line.empty()) continue;  // skip blank lines

        // 3) Split this one line into numeric cells, splitting on commas.
        std::istringstream ss(line);
        std::string cell;
        std::vector<double> values;
        while (std::getline(ss, cell, ',')) {
            // std::stod = "string to double". Turns the text "3.14" into 3.14.
            values.push_back(std::stod(cell));
        }

        // Which cell is the label? -1 (the default) means "last column".
        int label_idx = (label_col < 0)
                            ? static_cast<int>(values.size()) - 1
                            : label_col;

        // Separate the label from the features.
        int label = static_cast<int>(values[label_idx]);
        std::vector<double> features;
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (static_cast<int>(i) == label_idx) continue;  // don't feed the
            features.push_back(values[i]);                   // label as a feature
        }

        d.X.push_back(features);
        d.y.push_back(label);

        // n_classes = highest label seen + 1 (labels are 0, 1, 2, ...).
        if (label + 1 > d.n_classes) d.n_classes = label + 1;
    }

    if (d.X.empty()) {
        throw std::runtime_error("from_csv: file had no data rows: " + path);
    }

    // Every row has the same number of features; take it from the first row.
    d.n_features = static_cast<int>(d.X[0].size());

    std::cout << "Loaded " << d.X.size() << " rows, "
              << d.n_features << " features, "
              << d.n_classes << " classes from " << path << '\n';
    return d;
}

// ============================================================================
// StandardScaler -- z-score each FEATURE (column) so every column has mean 0
// and standard deviation 1. This is the single most important preprocessing
// step for numeric features: without it, a column measured in the thousands
// dominates a column measured in fractions, and the loss struggles to drop.
//
// The formula, per column j:      x' = (x - mean[j]) / stddev[j]
//
// GOLDEN RULE: fit() ONLY on the training set. Then transform() the training,
// validation, AND inference data with those SAME numbers. Re-fitting on the
// validation set is a classic bug (it leaks information between splits).
// ============================================================================

// fit -- LEARN the mean and stddev of each column, and remember them.
void StandardScaler::fit(const std::vector<std::vector<double>>& X) {
    if (X.empty()) return;

    const std::size_t n_samples  = X.size();
    const std::size_t n_features = X[0].size();

    // Start both accumulators at 0, one slot per feature (column).
    mean.assign(n_features, 0.0);
    stddev.assign(n_features, 0.0);

    // Pass 1: sum each column, then divide by the row count -> the mean.
    for (std::size_t i = 0; i < n_samples; ++i)
        for (std::size_t j = 0; j < n_features; ++j)
            mean[j] += X[i][j];
    for (std::size_t j = 0; j < n_features; ++j)
        mean[j] /= static_cast<double>(n_samples);

    // Pass 2: sum the squared distance from the mean -> the variance,
    // then take the square root -> the standard deviation.
    for (std::size_t i = 0; i < n_samples; ++i) {
        for (std::size_t j = 0; j < n_features; ++j) {
            const double diff = X[i][j] - mean[j];
            stddev[j] += diff * diff;
        }
    }
    for (std::size_t j = 0; j < n_features; ++j) {
        stddev[j] = std::sqrt(stddev[j] / static_cast<double>(n_samples));
        // A constant column has stddev 0 -> dividing by it gives inf/NaN.
        // Guard by treating "no spread" as a scale of 1 (leaves the value as-is).
        if (stddev[j] == 0.0) stddev[j] = 1.0;
    }
}

// transform -- APPLY the learned mean/stddev to X, in place.
// It is `const` because it does not change the scaler itself (mean/stddev),
// only the X you hand it (which is passed by non-const reference).
void StandardScaler::transform(std::vector<std::vector<double>>& X) const {
    for (std::size_t i = 0; i < X.size(); ++i)
        for (std::size_t j = 0; j < X[i].size(); ++j)
            X[i][j] = (X[i][j] - mean[j]) / stddev[j];
}

// ============================================================================
// DataLoader -- hands out shuffled MINI-BATCHES. Instead of training on one row
// at a time (noisy) or the whole dataset at once (slow, memory-heavy), real
// training processes small groups of ~32-256 rows. Each epoch we reshuffle so
// the model never sees the data in the same order twice.
//
// The trick: we never move the actual data. We keep a list of row INDICES in
// `order` and shuffle *that*. A batch is just a slice of `order`, and we copy
// out the rows those indices point to.
// ============================================================================

// Constructor. Note: `data(&d)` stores the ADDRESS of the passed-in dataset --
// `data` is a pointer, so the loader refers to the original rather than copying
// (potentially huge) data. No `= true` default here; it lives in the header.
DataLoader::DataLoader(const Dataset& d, int batch_size, bool shuffle)
    : data(&d), batch_size(batch_size), shuffle(shuffle), gen(42) {
    // Fill order with 0, 1, 2, ..., n-1  (every row's index, unshuffled).
    order.resize(d.X.size());
    for (std::size_t i = 0; i < order.size(); ++i)
        order[i] = static_cast<int>(i);

    if (shuffle) reshuffle();
}

// Randomly permute `order`. std::shuffle does the classic Fisher-Yates shuffle
// for us, drawing randomness from `gen`. Because `gen` is a member seeded once,
// each call advances it -> a different order every epoch, but reproducible
// across program runs (great for debugging).
void DataLoader::reshuffle() {
    std::shuffle(order.begin(), order.end(), gen);
}

// How many batches cover the whole dataset? This is CEILING division: with 10
// rows and batch_size 3 we need 4 batches (3 + 3 + 3 + 1), not 3. The
// "+ batch_size - 1" trick rounds up without using floating point.
int DataLoader::num_batches() const {
    int n = static_cast<int>(order.size());
    return (n + batch_size - 1) / batch_size;
}

// Build batch #b: take the slice order[start .. end) and copy out those rows.
Batch DataLoader::batch(int b) const {
    Batch out;

    std::size_t start = static_cast<std::size_t>(b) * static_cast<std::size_t>(batch_size);
    // The LAST batch may be short, so clamp the end to the number of rows.
    std::size_t end = std::min(start + static_cast<std::size_t>(batch_size), order.size());

    for (std::size_t k = start; k < end; ++k) {
        int row = order[k];                // the actual row index this slot points to
        out.X.push_back(data->X[row]);     // data->X == (*data).X  (arrow = deref a pointer)
        out.y.push_back(data->y[row]);
    }
    return out;
}

// ============================================================================
// train_val_split -- carve the data into a TRAINING set (used to fit weights)
// and a VALIDATION set (held back, used only to measure honest performance).
// Never judge a model on rows it trained on -- that's like grading a student on
// the exact questions they studied. This function is what gives you an honest
// yardstick, and what the StandardScaler "fit on train only" rule needs.
//
// It's a FREE function (not a member of any struct), so there is no `Foo::`
// prefix -- and, as always, no `= 0.8` default here; that lives in the header.
// It returns std::pair<Dataset,Dataset> = {train, val}.
// ============================================================================
std::pair<Dataset, Dataset> train_val_split(const Dataset& d, double train_frac) {
    // Shuffle the row indices first. If the file is ordered (e.g. all class-0
    // rows, then all class-1), a naive "first 80%" split would put nearly all of
    // one class in train and the other in val -- a disaster. Shuffling fixes it.
    std::vector<int> idx(d.X.size());
    for (std::size_t i = 0; i < idx.size(); ++i)
        idx[i] = static_cast<int>(i);

    std::mt19937 gen(42);   // fixed seed -> the SAME split every run (reproducible)
    std::shuffle(idx.begin(), idx.end(), gen);

    // How many rows go to training; the remainder go to validation.
    std::size_t n_train = static_cast<std::size_t>(train_frac * d.X.size());

    Dataset train, val;
    // Both halves describe the same problem, so copy the feature/class counts
    // from the source. (Don't recompute n_classes from each half -- val might
    // happen to miss a class, which would give it the wrong count.)
    train.n_features = val.n_features = d.n_features;
    train.n_classes  = val.n_classes  = d.n_classes;

    for (std::size_t k = 0; k < idx.size(); ++k) {
        const int row = idx[k];
        // `dst` is a REFERENCE -- an alias for whichever Dataset this row belongs
        // to. Writing through dst writes straight into train or val, no copy.
        Dataset& dst = (k < n_train) ? train : val;
        dst.X.push_back(d.X[row]);
        dst.y.push_back(d.y[row]);
    }

    return {train, val};   // braces build the std::pair for us
}
