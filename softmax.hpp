#ifndef SOFTMAX_HPP
#define SOFTMAX_HPP

#include <vector>

// Numerically-stable softmax (subtract the max before exp, or large logits
// overflow to inf). Your loss.cpp already depends on this. This file exists at
// the top level so `actual/` compiles on its own -- port your practice version
// here, or keep the reference below.
std::vector<double> softmax(const std::vector<double>& logits);

#endif
