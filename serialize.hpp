#ifndef SERIALIZE_HPP
#define SERIALIZE_HPP

#include <string>
#include "network.hpp"
#include "dataset.hpp"   // StandardScaler -- its mean/std must ship with the weights

// ============================================================================
// SERIALIZATION  --  saving and loading trained weights. You cannot deploy a
// model to AWS SageMaker (or anywhere) without this: training and serving are
// separate processes. Training WRITES a weights file; the inference server
// READS it and answers predictions.
//
// Keep the format simple and self-describing:
//   * a small header (magic number, version, layer count)
//   * for each layer: its type tag + its parameter arrays (W, b, gamma, ...)
// A plain binary dump is fine to start; upgrade to JSON or a real format later.
// ============================================================================

// Walks the Network's layers and writes the weights of each Linear and
// BatchNorm1d layer (activations and dropout have nothing to save).
void save_model(const Network& net, const std::string& path);
void load_model(Network& net, const std::string& path);

// Also save your StandardScaler's mean/std alongside the weights -- inference
// MUST apply the exact same feature scaling that training used, or predictions
// are garbage. This is the #1 train/serve bug in production tabular ML.
void save_scaler(const StandardScaler& scaler, const std::string& path);
void load_scaler(StandardScaler& scaler, const std::string& path);

#endif
