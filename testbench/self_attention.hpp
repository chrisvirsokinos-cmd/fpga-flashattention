#pragma once

// one head, 64 tokens
enum { Tokens = 64, KeyDim = 8, ValueDim = 4, QuerySize = Tokens * KeyDim,
       ScoreSize = Tokens * Tokens, ValueSize = Tokens * ValueDim };

void fast_self_attention(const float q[QuerySize], const float k[QuerySize],
                  const float v[ValueSize], float out[ValueSize]);

// extra DDR buffers for the baseline
void self_attention_baseline(const float* q, const float* k, const float* v,
                             float* scores, float* probabilities, float* out);
