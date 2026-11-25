"""Independent binary64 oracle. Inputs and outputs are lists of matrix rows."""

import math


def causal_attention(query, key, value):
    """Evaluate a dense masked score row and return probabilities and outputs."""
    scale = math.sqrt(len(query[0]))
    values_by_column = list(zip(*value))
    probabilities, output = [], []
    for i, q in enumerate(query):
        scores = [
            math.fsum(x * y for x, y in zip(q, k)) / scale if j <= i else -math.inf
            for j, k in enumerate(key)
        ]
        peak = max(scores)
        weights = [math.exp(score - peak) for score in scores]
        total = math.fsum(weights)
        p = [w / total for w in weights]
        probabilities.append(p)
        output.append([math.fsum(w * v for w, v in zip(p, col)) for col in values_by_column])
    return probabilities, output
