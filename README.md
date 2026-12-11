# nn-from-scratch-cpp

A neural network written from scratch in C++17, with no ML libraries. It classifies rows of numeric data (tabular data, like a CSV of measurements).

Everything is hand-written: the forward pass, backpropagation, the optimizer, and the training loop.

## What's in it

- Fully connected layers, ReLU, softmax with cross-entropy loss
- Backpropagation written out by hand for each layer
- AdamW optimizer (Adam with decoupled weight decay) and gradient clipping
- Learning-rate warmup followed by cosine decay
- BatchNorm and dropout, with separate train and eval modes
- Mini-batches, a train/validation split, and z-score scaling of the inputs
- Accuracy, macro-F1, precision/recall and a confusion matrix, with early stopping
- Saving and loading the trained weights and the scaler

The default model is Linear → BatchNorm → ReLU → Dropout → Linear.

## Build and run

```bash
make
./train                        # trains on a built-in synthetic dataset
./train data.csv [label_col]   # trains on your own numeric CSV and saves the model
./train predict data.csv       # loads the saved model and scores the rows
```

On the synthetic demo (2000 rows, 12 features, 3 classes), it reaches about 98% validation accuracy in a few epochs, then early stopping ends the run:

```
epoch 4  loss 0.168879  lr 0.002988  val_acc 0.9825  val_f1 0.982258   *best*
Early stopping at epoch 24 (no val improvement for 20 epochs)
```

## Files

| File | What it does |
|---|---|
| `layer.hpp` | Base class every layer implements (forward, backward) |
| `linear.cpp` | Fully connected layer and its gradients |
| `relu.cpp`, `softmax.cpp` | Activations |
| `loss.cpp` | Softmax + cross-entropy; the gradient is probs − one-hot |
| `regularization.cpp` | BatchNorm1d and Dropout |
| `optimizer.cpp` | AdamW, gradient clipping, learning-rate schedule |
| `network.cpp` | A stack of layers |
| `dataset.cpp` | CSV loading, train/val split, scaling, mini-batches |
| `metrics.cpp` | Accuracy, confusion matrix, precision/recall/F1 |
| `serialize.cpp` | Save and load weights and scaler |
| `train.cpp` | Training loop and command-line interface |
