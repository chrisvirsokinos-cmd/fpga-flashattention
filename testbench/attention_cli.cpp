// Small host driver. Input: N dk dv, then flattened Q, K and V, in that order.
#include "attention.hpp"

#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

static std::vector<float> read_matrix(std::size_t n, std::size_t d) {
    if (d == 0 || n == 0 || n > std::vector<float>().max_size() / d)
        throw std::invalid_argument("Invalid matrix dimensions");
    std::vector<float> matrix(n * d);
    for (float& x : matrix)
        if (!(std::cin >> x)) throw std::runtime_error("Missing or invalid input value");
    return matrix;
}

static void print(const std::vector<float>& matrix) {
    for (float x : matrix) std::cout << x << ' ';
    std::cout << '\n';
}

int main() {
    try {
        attention::Shape s{};
        if (!(std::cin >> s.tokens >> s.key_dim >> s.value_dim))
            throw std::runtime_error("Expected N dk dv");
        auto q = read_matrix(s.tokens, s.key_dim);
        auto k = read_matrix(s.tokens, s.key_dim);
        auto v = read_matrix(s.tokens, s.value_dim);
        const auto result = attention::causal_attention(s, q, k, v);
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        print(result.probabilities);
        print(result.output);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
