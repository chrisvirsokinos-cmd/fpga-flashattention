#include "self_attention.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

template<int Size>
bool read_values(std::istream& input, float (&data)[Size]) {
    for (int i = 0; i < Size; ++i)
        if (!(input >> data[i])) return false;
    return true;
}

int main() {
    std::ifstream fixture("vectors.txt");
    // check the vector sizes before reading the first case
    int count, n, dk, dv;
    if (!(fixture >> count >> n >> dk >> dv) || count != 8 ||
        n != Tokens || dk != KeyDim || dv != ValueDim) return 1;
    std::ofstream outputs("outputs.txt");
    if (!outputs) return 4;
    outputs << std::setprecision(9);
    float worst = 0;
    for (int test = 0; test < count; ++test) {
        float q[QuerySize], k[QuerySize], v[ValueSize], expected[ValueSize], out[ValueSize];
        if (!read_values(fixture, q) || !read_values(fixture, k) ||
            !read_values(fixture, v) || !read_values(fixture, expected)) return 2;
        // same test data for both kernels
#ifdef TEST_BASELINE
        static float scores[ScoreSize], probabilities[ScoreSize];
        self_attention_baseline(q, k, v, scores, probabilities, out);
#else
        fast_self_attention(q, k, v, out);
#endif
        for (int t = 0; t < ValueSize; ++t) {
            outputs << out[t] << (t + 1 == ValueSize ? '\n' : ' ');
            const float error = std::fabs(out[t] - expected[t]);
            // allow for rounding in the fixed point version
            const float tolerance = 1e-4f;
            if (!(error <= tolerance)) {
                std::cerr << "Mismatch: case=" << test << ", output=" << t
                          << ", actual=" << out[t] << ", expected=" << expected[t]
                          << ", error=" << error
                          << ", tolerance=" << tolerance
                          << std::endl;
                return 3;
            }
            if (error > worst) worst = error;
        }
    }
    std::cout << "PASS " << count << " hardware test vectors; max output error " << worst << '\n';
    return 0;
}
