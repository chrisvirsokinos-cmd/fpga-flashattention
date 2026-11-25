# Initial conventional kernel

Vitis HLS 2021.2, build 3367213, targeted `xc7z020clg400-1` using the Vivado IP flow. The provisional clock period was 10 ns. Each invocation computed one FP32 causal attention head with N=16, dk=8 and dv=4.

## HLS synthesis estimates

| Quantity | Reported value |
| --- | ---: |
| Estimated clock period | 7.300 ns |
| Clock uncertainty | 2.70 ns |
| Top-level latency range | 3,261–10,685 cycles |
| DSP slices | 50 / 220 |
| BRAM18 equivalents | 23 / 280 |
| LUTs | 10,754 / 53,200 |
| Flip-flops | 7,245 / 106,400 |

The scheduling log reports II=1 for each input load loop, II=2 for the softmax maximum scan, II=5 for the exponential/denominator loop, and II=5 for the output weighted sum. These are loop initiation intervals. The top-level report shows a sequential sequence of kernel invocations. The score pipeline accounts for 38 of the 50 estimated DSP slices.

The output loop updates one FP32 accumulator on each key iteration. Its II of five makes interleaving independent value channels a concrete first optimization experiment. The softmax denominator has a separate recurrence, so a faster output loop would address only part of the kernel latency.

## Verification

Vitis C simulation and Verilog C/RTL co-simulation both passed all eight fixed-shape vectors. Each reported a maximum absolute output difference of 2.38419e-7 from the FP32-rounded golden fixture. XSim reported minimum, average and maximum latency of 6,569, 6,572 and 6,596 cycles respectively. At the target period, the simulated average is 65.72 µs per invocation. XSim also emitted DSP48E1 OPMODE warnings with unknown control bits during simulation. The testbench checked all 512 returned values across the eight invocations.

The [flow](../hls/run.tcl) regenerates the fixtures and reports. See `conventional_hls/solution/syn/report/conventional_csynth.rpt` and `conventional_hls/solution/sim/report/conventional_cosim.rpt` in the build directory. Placed-and-routed timing, resource use, board latency and power remain unverified.
