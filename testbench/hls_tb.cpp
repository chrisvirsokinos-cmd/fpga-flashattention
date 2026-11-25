#include "../hls/conventional.hpp"
#include <cmath>
#include <fstream>
#include <iostream>

template<int Size>
bool read_values(std::istream& input, float (&data)[Size]) {
    for (int i = 0; i < Size; ++i)
        if (!(input >> data[i])) return false;
    return true;
}

int main() {
    std::ifstream fixture("vectors.txt");
    int count, n, dk, dv;
    if (!(fixture >> count >> n >> dk >> dv) || count <= 0 ||
        n != Tokens || dk != KeyDim || dv != ValueDim) return 1;
    float worst = 0;
    for (int test = 0; test < count; ++test) {
        float q[QuerySize], k[QuerySize], v[ValueSize], expected[ValueSize], out[ValueSize];
        if (!read_values(fixture, q) || !read_values(fixture, k) ||
            !read_values(fixture, v) || !read_values(fixture, expected)) return 2;
        conventional(q, k, v, out);
        for (int t = 0; t < ValueSize; ++t) {
            const float error = std::fabs(out[t] - expected[t]);
            if (!(error <= 2e-5f + 2e-5f * std::fabs(expected[t]))) {
                std::cerr << "Mismatch in case " << test << " at output " << t << '\n';
                return 3;
            }
            if (error > worst) worst = error;
        }
    }
    std::cout << "PASS " << count << " hardware test vectors; max output error " << worst << '\n';
    return 0;
}
