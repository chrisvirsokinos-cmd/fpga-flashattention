#include "self_attention.hpp"
#include <cmath>

// Row-major buffers supplied by the caller. Scores and probabilities each
// require Tokens * Tokens floats. Only the causal prefix of each row is used.
void self_attention_baseline(const float* q, const float* k, const float* v,
                                 float* scores, float* probabilities, float* out) {
#pragma HLS INTERFACE m_axi port=q offset=slave bundle=memory depth=QuerySize
#pragma HLS INTERFACE m_axi port=k offset=slave bundle=memory depth=QuerySize
#pragma HLS INTERFACE m_axi port=v offset=slave bundle=memory depth=ValueSize
#pragma HLS INTERFACE m_axi port=scores offset=slave bundle=memory depth=ScoreSize
#pragma HLS INTERFACE m_axi port=probabilities offset=slave bundle=memory depth=ScoreSize
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=memory depth=ValueSize
#pragma HLS INTERFACE s_axilite port=q bundle=control
#pragma HLS INTERFACE s_axilite port=k bundle=control
#pragma HLS INTERFACE s_axilite port=v bundle=control
#pragma HLS INTERFACE s_axilite port=scores bundle=control
#pragma HLS INTERFACE s_axilite port=probabilities bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    const float scale = 1.0f / std::sqrt(static_cast<float>(KeyDim));

    // S = Q K^T / sqrt(KeyDim)
    for (int i = 0; i < Tokens; ++i) {
        for (int j = 0; j <= i; ++j) {
            float dot = 0.0f;
            for (int d = 0; d < KeyDim; ++d)
                dot += q[i * KeyDim + d] * k[j * KeyDim + d];
            scores[i * Tokens + j] = dot * scale;
        }
    }

    // P = causal softmax(S)
    for (int i = 0; i < Tokens; ++i) {
        const int row = i * Tokens;
        float peak = scores[row];
        for (int j = 1; j <= i; ++j)
            if (scores[row + j] > peak) peak = scores[row + j];

        float denominator = 0.0f;
        for (int j = 0; j <= i; ++j) {
            const float weight = std::exp(scores[row + j] - peak);
            probabilities[row + j] = weight;
            denominator += weight;
        }
        for (int j = 0; j <= i; ++j)
            probabilities[row + j] /= denominator;
    }

    // O = P V
    for (int i = 0; i < Tokens; ++i) {
        for (int c = 0; c < ValueDim; ++c) {
            float sum = 0.0f;
            for (int j = 0; j <= i; ++j)
                sum += probabilities[i * Tokens + j] * v[j * ValueDim + c];
            out[i * ValueDim + c] = sum;
        }
    }
}
