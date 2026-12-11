# ============================================================================
# Build for the hand-written neural net (tabular / numeric data).
#
#   make train   -> build the training driver
#   make clean   -> remove built binaries
#
#   ./train          -> run the built-in synthetic demo
# ============================================================================

CXX      = g++
CXXFLAGS = -std=c++17 -Wall -Wextra -O2

TRAIN_SRC = train.cpp network.cpp linear.cpp relu.cpp loss.cpp softmax.cpp \
            regularization.cpp optimizer.cpp metrics.cpp dataset.cpp serialize.cpp

all: train

train: $(TRAIN_SRC)
	$(CXX) $(CXXFLAGS) -o train $(TRAIN_SRC)

clean:
	rm -f train model.bin scaler.bin model.meta

.PHONY: all clean
