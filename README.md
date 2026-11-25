# Causal attention on the PYNQ-Z2

Start with [the three loops in the C++ baseline](src/baseline/attention.cpp). The first computes scores, the second converts scores to probabilities, and the third applies those probabilities to the values. The input is one complete sequence for one decoder attention head. The project studies whether tiled FlashAttention improves latency, memory traffic and energy per token relative to an optimized conventional implementation on the same FPGA.

The repository tracks source code, testbenches, the Tcl build recipe, and compact verification results. The [Git ignore rules](.gitignore) opt these paths in explicitly. When adding a source directory, add its path and intended source types to those rules.

## Read one row by hand

For token 1 of a two-token sequence, let its query be `[2,0,0,0]`, the two keys be `[0,0,0,0]` and `[1,0,0,0]`, and the scalar values be 2 and 6. The two dot products are 0 and 2. Dividing by √4 gives scores of 0 and 1. Softmax assigns weights of 1/(1+e) and e/(1+e), giving an output of approximately 4.92423. Token 0 can see only itself, so its output is exactly 2 regardless of token 1. The test named `hand-scaled` checks these results.

For a general row i, the code subtracts its largest valid score before exponentiation. The largest exponential is then 1 and the denominator is at least 1. Every reduction visits only keys j ≤ i. The host API returns zeros above the probability diagonal. The hardware kernel leaves those storage locations unused. See [Vaswani et al., sections 3.2.1 and 3.2.3](https://arxiv.org/abs/1706.03762).

## Build and verify the host baseline

Use Python 3.8+ with its standard library and a C++17 compiler. From this directory, run the following in an **x64 Developer Command Prompt for Visual Studio**.

```bat
mkdir build
cd build
cl /nologo /EHsc /O2 /fp:precise /W4 /std:c++17 /I..\include ..\src\baseline\attention.cpp ..\testbench\attention_cli.cpp /Fe:attention_cli.exe
cd ..
python testbench\verify.py --exe build\attention_cli.exe
```

With GCC on Linux, the equivalent commands are:

```sh
mkdir -p build
g++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Iinclude src/baseline/attention.cpp testbench/attention_cli.cpp -o build/attention_cli
python3 testbench/verify.py --exe build/attention_cli
```

The [public C++ API](include/attention.hpp) accepts flat row-major Q and K arrays of shape N × dk, and V of shape N × dv. N, dk and dv are independent positive runtime dimensions. The input contract is finite FP32 data with representable dot products and output accumulations. Stable softmax protects the exponential stage. The C++ host code reports overflow in a dot product or output sum. The HLS kernel assumes inputs satisfy the contract.

The [Python golden model](src/reference/golden.py) uses binary64 arithmetic, an explicit mask, and accurately summed reductions. The [testbench](testbench/verify.py) supplies identical FP32 inputs to both paths and compares every probability and output against an absolute-plus-relative tolerance of 2e-5 + 2e-5 × |reference|. It also checks nonnegative normalized rows, exact mask zeros, single-token identity, uniform-attention prefix averages, and exact invariance to future-token edits. [Recorded host verification](results/host-verification.txt)

## First hardware architecture

The target is the PYNQ-Z2 with an XC7Z020-1CLG400C and 512 MB of board DDR3. The initial experiment uses a **provisional 10 ns clock constraint**. [PYNQ-Z2 board documentation](https://pynq.readthedocs.io/en/v2.7.0/pynq_overlays/pynqz2.html)

```text
DDR Q, K, V → shared AXI4 master → local Q, K, V buffers
                                      ↓
                             causal Q × K transpose
                                      ↓
                         16 × 16 score/probability array
                                      ↓
                             row maximum, exp, sum,
                             probability normalization
                                      ↓
                         weighted sum of local V rows
                                      ↓
                            shared AXI4 master → DDR O
```

The [HLS kernel](hls/conventional.cpp) uses compile-time N=16, dk=8, dv=4 for a short, inspectable RTL simulation. The only source pragmas configure interfaces. The AXI4-Lite control interface carries the buffer addresses and start/done control. A single AXI4 master reads Q, K and V into local arrays and writes O. See [AMD UG1399 on AXI4 master interfaces](https://docs.amd.com/r/2021.2-English/ug1399-vitis-hls/AXI4-Master-Interface).

At this size the dense FP32 intermediate requires 1,024 bytes. Local Q, K and V require another 1,280 bytes. The code requests 1,536 bytes of external array payload per execution, counting the three input matrices once and the output once. This is a count from array dimensions. AXI transaction overhead, bus utilization and physical DDR bandwidth require separate observation. Because the conventional intermediate fits on chip here, eliminating it with FlashAttention cannot save a DDR round trip for this shape. At larger N the intermediate alone grows as 4N² bytes.

## Reproduce the HLS run

Use Vitis HLS and Vivado 2021.2 with Python available as `python`. From the repository root in PowerShell, run the following. A short build path helps keep generated simulator paths within Windows path limits.

```powershell
$flow = (Resolve-Path hls/run.tcl).Path
$build = Join-Path $env:TEMP "attention-z2-hls"
New-Item -ItemType Directory -Force $build | Out-Null
Push-Location $build
& 'C:\Xilinx\Vitis_HLS\2021.2\bin\vitis_hls.bat' -f $flow
Pop-Location
```

The flow regenerates eight fixed-shape vectors using the independent golden model, runs C simulation, synthesizes the IP, and runs Verilog C/RTL co-simulation with XSim. Set `$env:ATTN_CLOCK_NS` before launching to override the requested period. The [shape declaration](hls/conventional.hpp) fixes the hardware dimensions. Update the matching hardware vectors when changing the shape.

## Research status

The host tests, Vitis C simulation, HLS synthesis and Verilog C/RTL co-simulation completed. The eight simulated hardware invocations averaged 6,572 cycles. [Initial HLS results and limitations](results/initial-hls.md)

The conventional kernel is the starting point for HLS experiments. Its dot product, softmax denominator, and value-weighted output each carry an FP32 addition across iterations. To choose the first optimization, inspect the loop schedule and test interleaving independent outputs or queries where a floating-point recurrence limits throughput. Record each variant against the same inputs, dimensions, clock constraint, interface and accuracy threshold. Keep this version available for regression.

The research comparison calls for an optimized conventional baseline, larger sequence lengths, and placed-and-routed timing before a claim about accelerator speedup. Board runtime, DDR traffic, power and energy require a separate measurement campaign.
