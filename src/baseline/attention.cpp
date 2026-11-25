#include "attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace attention {
namespace {

std::size_t elements(std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0 || rows > std::vector<float>().max_size() / cols)
        throw std::invalid_argument("Matrix dimensions must be positive and fit in memory");
    return rows * cols;
}

void validate(const std::vector<float>& matrix, std::size_t count) {
    if (matrix.size() != count)
        throw std::invalid_argument("Input size does not match its matrix dimensions");
    for (float x : matrix)
        if (!std::isfinite(x)) throw std::invalid_argument("Inputs must be finite");
}

}  // namespace

Result causal_attention(Shape shape, const std::vector<float>& query,
                        const std::vector<float>& key, const std::vector<float>& value) {
    const std::size_t n = shape.tokens, dk = shape.key_dim, dv = shape.value_dim;
    const auto query_size = elements(n, dk);
    const auto value_size = elements(n, dv);
    validate(query, query_size);
    validate(key, query_size);
    validate(value, value_size);

    Result result;
    auto& p = result.probabilities;
    p.resize(elements(n, n), 0.0f);
    result.output.resize(value_size, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

    // Stage 1: store scaled scores. K[j, :] is contiguous for each dot product.
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            float dot = 0.0f;
            for (std::size_t k = 0; k < dk; ++k)
                dot += query[i * dk + k] * key[j * dk + k];
            if (!std::isfinite(dot)) throw std::overflow_error("FP32 dot product overflow");
            p[i * n + j] = dot * scale;
        }
    }

    // Stage 2: overwrite each valid prefix with its softmax probabilities.
    // Each prefix contains its diagonal, so at least one exponential equals one.
    for (std::size_t i = 0; i < n; ++i) {
        float* row = p.data() + i * n;
        const float maximum = *std::max_element(row, row + i + 1);
        float denominator = 0.0f;
        for (std::size_t j = 0; j <= i; ++j) {
            row[j] = std::exp(row[j] - maximum);
            denominator += row[j];
        }
        for (std::size_t j = 0; j <= i; ++j) row[j] /= denominator;
    }

    // Stage 3: each probability weights one entire contiguous row of V.
    for (std::size_t i = 0; i < n; ++i) {
        float* out = result.output.data() + i * dv;
        for (std::size_t j = 0; j <= i; ++j) {
            const float weight = p[i * n + j];
            for (std::size_t c = 0; c < dv; ++c)
                out[c] += weight * value[j * dv + c];
        }
        for (std::size_t c = 0; c < dv; ++c)
            if (!std::isfinite(out[c])) throw std::overflow_error("FP32 output overflow");
    }
    return result;
}

}  // namespace attention
