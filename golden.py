# reference for the testbench

import math


def causal_attention(query, key, value):
    scale = math.sqrt(len(query[0]))
    # group V by column for the dot products
    values_by_column = list(zip(*value))
    probabilities, output = [], []
    for i, q in enumerate(query):
        # exp(-inf) gives zero for future tokens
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
