"""Run the host differential tests, or generate golden vectors for Vitis HLS."""

import argparse
import math
import random
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "reference"))
from golden import causal_attention

SEED = 20261125
ATOL = RTOL = 2e-5


def fp32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def flatten(matrix):
    return [x for row in matrix for x in row]


def matrices(rng, n, dk, dv):
    def draw(width):
        return [[fp32(rng.gauss(0, 1)) for _ in range(width)] for _ in range(n)]
    return draw(dk), draw(dk), draw(dv)


def cases():
    rng = random.Random(SEED)
    yield "hand-scaled", ([[0, 0, 0, 0], [2, 0, 0, 0]], [[0, 0, 0, 0], [1, 0, 0, 0]], [[2], [6]])
    for n, dk, dv in [(1, 3, 5), (3, 1, 4), (7, 5, 3), (15, 8, 4),
                      (16, 8, 4), (17, 8, 4), (33, 16, 7), (64, 32, 16)]:
        yield f"random-{n}-{dk}-{dv}", matrices(rng, n, dk, dv)
    yield from fixed_shape_cases()


def fixed_shape_cases():
    rng = random.Random(SEED + 1)
    q, k, v = matrices(rng, 16, 8, 4)
    zeros = [[0.0] * 8 for _ in q]
    yield "zero", (zeros, zeros, [[0.0] * 4 for _ in v])
    yield "prefix-average", (zeros, k, v)
    yield "identical-q-k", (q, q, v)
    yield "repeated-keys", (q, [k[0]] * len(k), v)
    # Logits far exceed the unshifted exponential's representable range.
    large_q = [[64.0] * 8 for _ in q]
    large_k = [[64.0 * (-1)**i] * 8 for i in range(len(k))]
    yield "extreme", (large_q, large_k, v)
    yield "negative-logits", (large_q, [[-64.0 - i] * 8 for i in range(len(k))], v)
    yield "causal-original", (q, k, v)
    new_q, new_k, new_v = matrices(rng, 16, 8, 4)
    yield "causal-edited", (q[:7] + new_q[7:], k[:7] + new_k[7:], v[:7] + new_v[7:])


def encode(matrix):
    return " ".join(str(x) for x in flatten(matrix))


def write_hls(path):
    vectors = list(fixed_shape_cases())
    with path.open("w", encoding="ascii") as f:
        print(len(vectors), 16, 8, 4, file=f)
        for _, (q, k, v) in vectors:
            _, out = causal_attention(q, k, v)
            for matrix in (q, k, v, out):
                print(encode(matrix), file=f)


def check(actual, expected, label):
    if len(actual) != len(expected):
        raise AssertionError(f"{label}: wrong number of elements")
    for i, (a, e) in enumerate(zip(actual, expected)):
        if not math.isfinite(a) or abs(a - e) > ATOL + RTOL * abs(e):
            raise AssertionError(f"{label}[{i}]: got {a}, expected {e}")


def verify(binary):
    differences = []
    relative = []
    prefixes = {}
    count = 0
    for name, (q, k, v) in cases():
        n, dk, dv = len(q), len(q[0]), len(v[0])
        data = "\n".join([f"{n} {dk} {dv}", encode(q), encode(k), encode(v)])
        proc = subprocess.run([str(binary)], input=data, text=True, capture_output=True)
        if proc.returncode:
            raise RuntimeError(f"{name}: {proc.stderr}")
        p_line, out_line = proc.stdout.splitlines()
        # The C++ driver writes round-trippable binary32 decimals.
        p, out = ([fp32(float(x)) for x in line.split()] for line in (p_line, out_line))
        gold_p, gold_out = causal_attention(q, k, v)
        expected = flatten(gold_out)
        check(p, flatten(gold_p), name + "/P")
        check(out, expected, name + "/O")
        for i in range(n):
            row = p[i*n:(i+1)*n]
            if any(x < 0 for x in row) or any(row[i+1:]) or abs(sum(row) - 1) > ATOL:
                raise AssertionError(f"{name}: invalid probability row {i}")
        if out[:dv] != v[0]:
            raise AssertionError(f"{name}: first token must reproduce V[0]")
        if name == "hand-scaled":
            check(out, [2, (2 + 6 * math.e) / (1 + math.e)], name)
        if name == "prefix-average":
            for i in range(n):
                check(out[i*dv:(i+1)*dv], [sum(row[c] for row in v[:i+1]) / (i+1)
                                            for c in range(dv)], name)
        if name.startswith("causal-"):
            prefixes[name] = (p[:7*n], out[:7*dv])
        differences.extend(abs(a-e) for a, e in zip(out, expected))
        relative.extend(abs((a-e)/e) for a, e in zip(out, expected) if abs(e) >= 1e-3)
        count += 1
        print(f"PASS {name}  N={n} dk={dk} dv={dv}")
    if prefixes["causal-original"] != prefixes["causal-edited"]:
        raise AssertionError("Future edits changed an earlier result")
    mean = math.fsum(differences) / len(differences)
    rms = math.sqrt(math.fsum(x*x for x in differences) / len(differences))
    print(f"PASS {count} cases, {len(differences)} output elements; future-token invariance passed")
    print(f"Output max_abs={max(differences):.6g} mean_abs={mean:.6g} RMSE={rms:.6g}")
    print(f"Max relative error for |reference| >= 1e-3: {max(relative):.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--exe", type=Path, help="compiled host attention_cli")
    group.add_argument("--write-hls", type=Path, help="write the fixed-shape HLS test vectors")
    args = parser.parse_args()
    if args.write_hls:
        write_hls(args.write_hls)
    else:
        verify(args.exe.resolve())
