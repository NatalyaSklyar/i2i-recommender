#pragma once
#include "data.hpp"
#include <array>
#include <random>

namespace rec {

// A compact numeric-only CatBoost scorer for the large, variable-size pool.
// Export validates the model type, feature indices and raw predictions.
struct Selector {
    static constexpr int DEPTH = 5;
    struct Tree {
        int depth = 0;
        int idx[DEPTH]{};
        float border[DEPTH]{};
        float values[1 << DEPTH]{};
    };
    float scale = 1, bias = 0;
    vector<Tree> trees;

    void load(const Path &file, int n_features) {
        std::ifstream input(file);
        int n = 0;
        if (!(input >> n >> scale >> bias) || n <= 0 || n > 1000)
            throw std::runtime_error("Bad selector");
        trees.resize(n);
        for (auto &tree : trees) {
            input >> tree.depth;
            if (tree.depth < 0 || tree.depth > DEPTH)
                throw std::runtime_error("Unexpected tree depth");
            for (int j = 0; j < tree.depth; ++j) {
                input >> tree.idx[j] >> tree.border[j];
                if (tree.idx[j] < 0 || tree.idx[j] >= n_features)
                    throw std::runtime_error("Bad feature index");
            }
            for (int j = 0; j < (1 << tree.depth); ++j)
                input >> tree.values[j];
            if (!input)
                throw std::runtime_error("Truncated selector");
        }
    }

    float score(const float *x) const {
        float total = 0;
        for (auto &t : trees) {
            int leaf = 0;
            for (int j = 0; j < t.depth; ++j)
                leaf |= (x[t.idx[j]] > t.border[j]) << j;
            total += t.values[leaf];
        }
        return total * scale + bias;
    }
};
} // namespace rec
