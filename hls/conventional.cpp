#include "conventional.hpp"
#include <hls_math.h>

void conventional(const float q[QuerySize], const float k[QuerySize],
                  const float v[ValueSize], float out[ValueSize]) {
#pragma HLS INTERFACE m_axi port=q offset=slave bundle=memory depth=QuerySize
#pragma HLS INTERFACE m_axi port=k offset=slave bundle=memory depth=QuerySize
#pragma HLS INTERFACE m_axi port=v offset=slave bundle=memory depth=ValueSize
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=memory depth=ValueSize
#pragma HLS INTERFACE s_axilite port=q bundle=control
#pragma HLS INTERFACE s_axilite port=k bundle=control
#pragma HLS INTERFACE s_axilite port=v bundle=control
#pragma HLS INTERFACE s_axilite port=out bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
    float queries[QuerySize], keys[QuerySize], values[ValueSize];
    float probability[Tokens][Tokens];
    const float scale = 1.0f / hls::sqrtf(static_cast<float>(KeyDim));

load_q:
    for (int t = 0; t < QuerySize; ++t) queries[t] = q[t];
load_k:
    for (int t = 0; t < QuerySize; ++t) keys[t] = k[t];
load_v:
    for (int t = 0; t < ValueSize; ++t) values[t] = v[t];

score_rows:
    for (int i = 0; i < Tokens; ++i) {
        for (int j = 0; j <= i; ++j) {
            float dot = 0;
            for (int d = 0; d < KeyDim; ++d)
                dot += queries[i * KeyDim + d] * keys[j * KeyDim + d];
            probability[i][j] = dot * scale;
        }
    }

softmax_rows:
    for (int i = 0; i < Tokens; ++i) {
        float peak = probability[i][0];
        for (int j = 1; j <= i; ++j)
            if (probability[i][j] > peak) peak = probability[i][j];
        float denominator = 0;
        for (int j = 0; j <= i; ++j) {
            float weight = hls::expf(probability[i][j] - peak);
            probability[i][j] = weight;
            denominator += weight;
        }
        for (int j = 0; j <= i; ++j) probability[i][j] /= denominator;
    }

output_rows:
    for (int i = 0; i < Tokens; ++i) {
        for (int c = 0; c < ValueDim; ++c) {
            float sum = 0;
            for (int j = 0; j <= i; ++j)
			#pragma HLS PIPELINE II=1
            	sum += probability[i][j] * values[j * ValueDim + c];
            out[i * ValueDim + c] = sum;
        }
    }
}
