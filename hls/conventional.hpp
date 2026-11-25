#pragma once

// A small, fixed prefill problem for initial C/RTL verification.
enum { Tokens = 16, KeyDim = 8, ValueDim = 4, QuerySize = Tokens * KeyDim,
       ValueSize = Tokens * ValueDim };

void conventional(const float q[QuerySize], const float k[QuerySize],
                  const float v[ValueSize], float out[ValueSize]);
