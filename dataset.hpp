#ifndef DATASET_HPP
#define DATASET_HPP

#include <string>
#include <vector>
#include <random>   // std::mt19937, for reproducible shuffling
#include <utility>  // std::pair

// ============================================================================
// DATASET  --  everything about loading and preparing *tabular / numeric* data
// (rows of numbers, like a spreadsheet or CSV), NOT images.
//
// This is where "real ML" actually spends most of its time. A model is only as
// good as the pipeline feeding it. For tabular data the professional steps are:
//   1. Load a CSV into a matrix X (n_samples x n_features) and labels y.
//   2. Split into train / validation (never evaluate on data you trained on).
//   3. STANDARDIZE features (z-score: subtract mean, divide by std) -- this is
//      the single most important preprocessing step for numeric features, and
//      the reason your loss can refuse to go down if you skip it.
//   4. Iterate in shuffled MINI-BATCHES (not one sample at a time).
// ============================================================================

struct Dataset {
    std::vector<std::vector<double>> X;  // n_samples x n_features
    std::vector<int>                 y;  // class label per sample
    int n_features = 0;
    int n_classes  = 0;

    // Load numeric CSV. label_col = which column holds the integer class label.
    // Parses the file, fills X and y, and infers n_features / n_classes.
    static Dataset from_csv(const std::string& path, int label_col = -1);
};

// Z-score scaler. FIT it on the training set only, then APPLY the SAME mean/std
// to the validation and inference data (a classic bug is re-fitting per split).
struct StandardScaler {
    std::vector<double> mean;
    std::vector<double> stddev;   // NOT "std" -- that name collides with the std namespace

    void fit(const std::vector<std::vector<double>>& X);
    void transform(std::vector<std::vector<double>>& X) const;
    // Save/load mean+stddev so inference (e.g. in SageMaker) matches training.
};

// One mini-batch: a handful of rows and their labels, ready to train on.
struct Batch {
    std::vector<std::vector<double>> X;
    std::vector<int>                 y;
};

// Shuffled mini-batch iterator. Real training feeds batches of ~32-256 rows.
struct DataLoader {
    const Dataset* data;      // points at the dataset (NOT a copy of it)
    int  batch_size;
    bool shuffle;
    std::vector<int> order;   // index permutation, reshuffled each epoch
    std::mt19937 gen;         // seeded once -> shuffles differ per epoch but repeat across runs

    DataLoader(const Dataset& d, int batch_size, bool shuffle = true);

    int   num_batches() const;   // how many batches make up one epoch
    Batch batch(int b) const;    // the rows belonging to batch #b (0-based)
    void  reshuffle();           // permute `order`; call once at the start of each epoch
};

// Split into train / val by fraction (e.g. 0.8). Shuffle before splitting.
std::pair<Dataset, Dataset> train_val_split(const Dataset& d, double train_frac = 0.8);

#endif
