// ============================================================================
// train.cpp -- the REAL training driver.
//
// This is the file that turns a pile of layers into a professional-grade
// trainer. It ties together every other file in this directory:
//   dataset.hpp   -> load a CSV, split train/val, standardize, mini-batch
//   network.hpp   -> the MLP itself (Linear + BatchNorm + ReLU + Dropout)
//   loss.hpp      -> softmax cross-entropy (mean over the batch)
//   optimizer.hpp -> Adam/AdamW + gradient clipping + warmup-cosine LR schedule
//   metrics.hpp   -> accuracy / precision / recall / F1 on the VALIDATION set
//   serialize.hpp -> save the trained weights + scaler so you can deploy
//
// Three ways to run it:
//   ./train                     # self-contained synthetic demo (no data needed)
//   ./train data.csv [label_col]# train on a real numeric CSV, save model+scaler
//   ./train predict data.csv    # load the saved model+scaler and score rows
//
// The training LOOP itself (the epoch/batch structure with Adam, clipping,
// scheduling, validation, and early stopping) is identical to what a PyTorch
// trainer does -- you're just seeing every step spelled out.
// ============================================================================

#include "dataset.hpp"
#include "loss.hpp"
#include "linear.hpp"
#include "metrics.hpp"
#include "network.hpp"
#include "optimizer.hpp"
#include "regularization.hpp"
#include "relu.hpp"
#include "serialize.hpp"

#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

// ---- Hyperparameters (the knobs a real trainer exposes) -------------------
namespace hp {
    constexpr int    HIDDEN      = 32;      // width of the hidden layer
    constexpr int    EPOCHS      = 100;     // full passes over the training set
    constexpr int    BATCH_SIZE  = 32;      // rows per optimizer step
    constexpr double BASE_LR     = 3e-3;    // peak learning rate (after warmup)
    constexpr double MIN_LR      = 1e-5;    // floor the cosine schedule decays to
    constexpr double WEIGHT_DECAY= 1e-4;    // AdamW regularization strength
    constexpr double DROPOUT_P   = 0.10;    // fraction of hidden units dropped
    constexpr double CLIP_NORM   = 5.0;     // gradient global-norm cap
    constexpr int    PATIENCE    = 20;      // early-stop after N epochs w/o improvement
    constexpr double WARMUP_FRAC = 0.05;    // fraction of total steps spent warming up
}

// Filenames the model artifact is written to (see SAGEMAKER.md: these three are
// what you'd zip into model.tar.gz and ship to an inference server).
static const std::string MODEL_PATH  = "model.bin";
static const std::string SCALER_PATH = "scaler.bin";
static const std::string META_PATH   = "model.meta";  // architecture dims

// ============================================================================
// build_net -- assemble the SAME architecture for training and for inference.
// Both paths must construct an identical layer stack before load_model() can
// pour the saved weights back in, so we build it in exactly one place.
//
//   Linear -> BatchNorm -> ReLU -> Dropout -> Linear
//
// A small but genuinely professional tabular MLP.
// ============================================================================
static void build_net(Network& net, int in_features, int hidden, int n_classes) {
    net.add(new Linear(in_features, hidden));
    net.add(new BatchNorm1d(hidden));      // stabilizes training on raw features
    net.add(new relu());
    net.add(new Dropout(hp::DROPOUT_P));   // regularization (train-only)
    net.add(new Linear(hidden, n_classes));
}

// ============================================================================
// make_synthetic -- generate a linearly-separable-ish tabular dataset so the
// program runs end-to-end with zero setup. n_classes Gaussian blobs, each
// centered at a different point, with some overlap so ~perfect accuracy is NOT
// trivial (that's what makes the metrics interesting). This mimics what
// sklearn's make_classification gives you, but hand-rolled.
// ============================================================================
static Dataset make_synthetic(int n_samples, int n_features, int n_classes) {
    Dataset d;
    d.n_features = n_features;
    d.n_classes  = n_classes;

    std::mt19937 gen(7);
    // Wide noise relative to how far apart the class centers sit, so the blobs
    // OVERLAP. That overlap is deliberate: it keeps the problem from being
    // trivially separable, so val accuracy lands around ~0.9 and the metrics
    // (and regularization) actually mean something.
    std::normal_distribution<double> noise(0.0, 1.6);
    std::uniform_int_distribution<int> pick_class(0, n_classes - 1);

    // Give each class a random "center" in feature space.
    std::vector<std::vector<double>> centers(n_classes, std::vector<double>(n_features));
    std::normal_distribution<double> center_spread(0.0, 1.7);
    for (int c = 0; c < n_classes; ++c)
        for (int j = 0; j < n_features; ++j)
            centers[c][j] = center_spread(gen);

    for (int i = 0; i < n_samples; ++i) {
        const int c = pick_class(gen);
        std::vector<double> row(n_features);
        for (int j = 0; j < n_features; ++j)
            row[j] = centers[c][j] + noise(gen);   // center + Gaussian noise
        d.X.push_back(std::move(row));
        d.y.push_back(c);
    }
    std::cout << "Synthetic dataset: " << n_samples << " rows, "
              << n_features << " features, " << n_classes << " classes\n";
    return d;
}

// ============================================================================
// evaluate -- run the (held-out) validation set through the net in EVAL mode and
// return accuracy + macro-F1. Eval mode matters: it flips BatchNorm to its
// running stats and turns Dropout off, so the numbers reflect how the model
// behaves at inference time.
// ============================================================================
struct EvalResult { double accuracy; double macro_f1; };

static EvalResult evaluate(Network& net, const Dataset& val) {
    const bool prev = Mode::training;
    Mode::training = false;                       // <-- eval semantics
    Matrix logits = net.forward_batch(val.X);
    Mode::training = prev;

    const double acc = accuracy(logits, val.y);
    const auto cm    = confusion_matrix(logits, val.y, val.n_classes);
    const double f1  = macro_average(f1_per_class(cm));
    return {acc, f1};
}

// ============================================================================
// train_model -- the full professional training loop.
// ============================================================================
static void train_model(const Dataset& full) {
    // 1) Split off a validation set BEFORE touching the data, so nothing about
    //    val ever leaks into training (including the scaler stats).
    auto [train, val] = train_val_split(full, 0.8);
    std::cout << "Split: " << train.X.size() << " train / "
              << val.X.size() << " val\n";

    // 2) Standardize. Fit ONLY on train, then apply those same numbers to both.
    StandardScaler scaler;
    scaler.fit(train.X);
    scaler.transform(train.X);
    scaler.transform(val.X);

    // 3) Build the network + collect its parameters once for the optimizer.
    Network net;
    build_net(net, full.n_features, hp::HIDDEN, full.n_classes);
    std::vector<ParamRef> params = net.parameters();
    std::cout << "Model has " << params.size() << " trainable parameters\n";

    // 4) Optimizer: AdamW (Adam + decoupled weight decay).
    Adam opt(hp::BASE_LR, 0.9, 0.999, 1e-8, hp::WEIGHT_DECAY);

    // 5) Mini-batch loader + schedule bookkeeping (schedule counts STEPS).
    DataLoader loader(train, hp::BATCH_SIZE, /*shuffle=*/true);
    const long steps_per_epoch = loader.num_batches();
    const long total_steps     = steps_per_epoch * hp::EPOCHS;
    const long warmup_steps    = static_cast<long>(hp::WARMUP_FRAC * total_steps);
    long step = 0;

    // 6) Early-stopping state. We keep the BEST model on disk and reload it at
    //    the end, so a late-training degradation can never cost us accuracy.
    double best_f1 = -1.0;
    int    best_epoch = -1;
    int    epochs_since_improve = 0;

    for (int epoch = 0; epoch < hp::EPOCHS; ++epoch) {
        Mode::training = true;       // BatchNorm uses batch stats; Dropout fires
        loader.reshuffle();          // new batch order every epoch

        double epoch_loss = 0.0;
        for (int b = 0; b < loader.num_batches(); ++b) {
            const Batch batch = loader.batch(b);

            // ---- forward -> loss -> backward -------------------------------
            Matrix logits = net.forward_batch(batch.X);
            Matrix dL_dz;
            const double L = cross_entropy_loss_batch(logits, batch.y, dL_dz);
            net.backward_batch(dL_dz);
            epoch_loss += L;

            // ---- clip -> schedule -> step ----------------------------------
            clip_grad_norm(params, hp::CLIP_NORM);                 // safety rail
            opt.lr = warmup_cosine_lr(step, warmup_steps, total_steps,
                                      hp::BASE_LR, hp::MIN_LR);     // set LR for this step
            opt.step(params);                                      // AdamW update
            ++step;
        }
        epoch_loss /= loader.num_batches();

        // ---- validation + early stopping ----------------------------------
        const EvalResult ev = evaluate(net, val);
        const bool improved = ev.macro_f1 > best_f1 + 1e-6;
        if (improved) {
            best_f1 = ev.macro_f1;
            best_epoch = epoch;
            epochs_since_improve = 0;
            save_model(net, MODEL_PATH);        // checkpoint the best model only
        } else {
            ++epochs_since_improve;
        }

        if (epoch % 10 == 0 || epoch == hp::EPOCHS - 1 || improved) {
            std::cout << "epoch " << epoch
                      << "  loss " << epoch_loss
                      << "  lr " << opt.lr
                      << "  val_acc " << ev.accuracy
                      << "  val_f1 " << ev.macro_f1
                      << (improved ? "   *best*" : "")
                      << '\n';
        }

        if (epochs_since_improve >= hp::PATIENCE) {
            std::cout << "Early stopping at epoch " << epoch
                      << " (no val improvement for " << hp::PATIENCE << " epochs)\n";
            break;
        }
    }

    // 7) Persist the scaler + architecture alongside the best weights. The best
    //    weights are already on disk (saved at each improvement).
    save_scaler(scaler, SCALER_PATH);
    std::ofstream meta(META_PATH);
    meta << full.n_features << ' ' << hp::HIDDEN << ' ' << full.n_classes << '\n';

    std::cout << "\nBest val macro-F1 " << best_f1
              << " at epoch " << best_epoch << "\n"
              << "Saved: " << MODEL_PATH << ", " << SCALER_PATH
              << ", " << META_PATH << "\n";

    // 8) Final honest report: reload the BEST checkpoint and print its full
    //    confusion matrix on the validation set.
    Network best;
    build_net(best, full.n_features, hp::HIDDEN, full.n_classes);
    load_model(best, MODEL_PATH);

    Mode::training = false;
    Matrix logits = best.forward_batch(val.X);
    const auto cm = confusion_matrix(logits, val.y, val.n_classes);
    std::cout << "\nValidation confusion matrix (rows = true, cols = pred):\n";
    for (const auto& row : cm) {
        for (int v : row) std::cout << '\t' << v;
        std::cout << '\n';
    }
    const auto rec = recall_per_class(cm);
    const auto pre = precision_per_class(cm);
    for (int c = 0; c < val.n_classes; ++c)
        std::cout << "class " << c << "  precision " << pre[c]
                  << "  recall " << rec[c] << '\n';
}

// ============================================================================
// predict_cmd -- load the saved artifact and score a CSV. This is the exact
// logic that would live inside a SageMaker /invocations handler (SAGEMAKER.md):
// load meta -> rebuild net -> load weights -> load scaler -> transform -> argmax.
// ============================================================================
static int predict_cmd(const std::string& csv_path, int label_col) {
    // Rebuild the architecture from the saved dims, then pour the weights in.
    int in_features = 0, hidden = 0, n_classes = 0;
    std::ifstream meta(META_PATH);
    if (!meta || !(meta >> in_features >> hidden >> n_classes)) {
        std::cerr << "predict: cannot read " << META_PATH
                  << " -- train a model first.\n";
        return 1;
    }

    Network net;
    build_net(net, in_features, hidden, n_classes);
    load_model(net, MODEL_PATH);

    StandardScaler scaler;
    load_scaler(scaler, SCALER_PATH);

    Dataset d = Dataset::from_csv(csv_path, label_col);
    scaler.transform(d.X);   // SAME scaling training used -- non-negotiable

    Mode::training = false;
    Matrix logits = net.forward_batch(d.X);

    std::size_t correct = 0;
    for (std::size_t i = 0; i < d.X.size(); ++i) {
        const int pred = argmax(logits[i]);
        if (pred == d.y[i]) ++correct;
        if (i < 10)   // don't spam: show the first handful
            std::cout << "row " << i << "  pred " << pred
                      << "  actual " << d.y[i] << '\n';
    }
    std::cout << "accuracy on " << csv_path << ": "
              << static_cast<double>(correct) / d.X.size() << '\n';
    return 0;
}

// ============================================================================
// main -- tiny CLI dispatcher.
// ============================================================================
int main(int argc, char** argv) {
    // ./train predict <csv> [label_col]
    if (argc >= 3 && std::string(argv[1]) == "predict") {
        const int label_col = (argc >= 4) ? std::stoi(argv[3]) : -1;
        return predict_cmd(argv[2], label_col);
    }

    // ./train <csv> [label_col]
    if (argc >= 2) {
        const int label_col = (argc >= 3) ? std::stoi(argv[2]) : -1;
        Dataset d = Dataset::from_csv(argv[1], label_col);
        train_model(d);
        return 0;
    }

    // ./train  (no args) -> self-contained synthetic demo
    std::cout << "No CSV given -- running the built-in synthetic demo.\n"
                 "(Use `./train yourdata.csv` to train on real data.)\n\n";
    Dataset d = make_synthetic(/*n_samples=*/2000, /*n_features=*/12, /*n_classes=*/3);
    train_model(d);
    return 0;
}
