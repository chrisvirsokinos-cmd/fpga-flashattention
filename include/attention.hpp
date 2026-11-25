#pragma once

#include <cstddef>
#include <vector>

namespace attention {

// All matrices use contiguous row-major storage. K is supplied as N x dk.
struct Shape {
    std::size_t tokens;
    std::size_t key_dim;
    std::size_t value_dim;
};

struct Result {
    std::vector<float> probabilities;  // N x N, zeros above the diagonal
    std::vector<float> output;         // N x dv
};

Result causal_attention(Shape shape, const std::vector<float>& query,
                        const std::vector<float>& key, const std::vector<float>& value);

}  // namespace attention
