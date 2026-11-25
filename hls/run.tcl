# Run from a writable build directory. Source paths resolve relative to this file.
set here [file dirname [file normalize [info script]]]
set root [file dirname $here]
set period 10.0
if {[info exists ::env(ATTN_CLOCK_NS)]} { set period $::env(ATTN_CLOCK_NS) }
exec python [file join $root testbench verify.py] --write-hls [file normalize vectors.txt]
open_project conventional_hls
set_top conventional
add_files [file join $here conventional.cpp]
add_files -tb [file join $root testbench hls_tb.cpp]
add_files -tb [file normalize vectors.txt]
open_solution solution -flow_target vivado
set_part xc7z020clg400-1
create_clock -period $period -name default
csim_design
csynth_design
cosim_design -rtl verilog -tool xsim
exit
