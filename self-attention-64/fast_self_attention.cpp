#include "self_attention.hpp"
#include <hls_math.h>
#include <ap_fixed.h>
#include <algorithm>
#include <hls_stream.h>

using qk_t  = ap_fixed<24, 8, AP_RND, AP_SAT>;
using dot_t = ap_fixed<51, 19>;
using sum_t = ap_fixed<32, 10>;
using acc_t = ap_fixed<32, 12, AP_RND, AP_SAT>;

constexpr int Pairs = Tokens * (Tokens + 1) / 2;

struct qrow_t { qk_t v[KeyDim]; };
struct row_t  { float v[ValueDim]; };

// ---------------------------------------------------------------- loaders
static void load_q(const float q[QuerySize], hls::stream<qrow_t>& out) {
    #pragma HLS INLINE off
    qrow_t r;
    load_q_loop:
    for (int t = 0; t < QuerySize; ++t) {
        #pragma HLS PIPELINE II=1
        r.v[t % KeyDim] = qk_t(q[t]);
        if (t % KeyDim == KeyDim - 1) out.write(r);
    }
}

static void load_k(const float k[QuerySize], hls::stream<qrow_t>& out) {
    #pragma HLS INLINE off
    qrow_t r;
    load_k_loop:
    for (int t = 0; t < QuerySize; ++t) {
        #pragma HLS PIPELINE II=1
        r.v[t % KeyDim] = qk_t(k[t]);
        if (t % KeyDim == KeyDim - 1) out.write(r);
    }
}

static void load_v(const float v[ValueSize], hls::stream<row_t>& out) {
    #pragma HLS INLINE off
    row_t r;
    load_v_loop:
    for (int t = 0; t < ValueSize; ++t) {
        #pragma HLS PIPELINE II=1
        r.v[t % ValueDim] = v[t];
        if (t % ValueDim == ValueDim - 1) out.write(r);
    }
}

// ---------------------------------------------------------------- scores
static void produce_scores(hls::stream<qrow_t>& qs,
                           hls::stream<qrow_t>& ks,
                           hls::stream<float>& score_fifo) {
    #pragma HLS INLINE off

    const float scale = 1.0f / hls::sqrtf(static_cast<float>(KeyDim));

    qrow_t qrow, krow;                 // current query row / newest key row
    qk_t kbuf[Tokens][KeyDim];         // keys of previous tokens
    #pragma HLS ARRAY_PARTITION variable=kbuf complete dim=2
    #pragma HLS BIND_STORAGE variable=kbuf type=ram_2p impl=lutram

    int i = 0, j = 0;

    score_rows:
    for (int n = 0; n < Pairs; ++n) {
        #pragma HLS PIPELINE II=1
        //#pragma HLS DEPENDENCE variable=kbuf inter false

        if (j == 0) {                  // new token arrives
            qrow = qs.read();
            krow = ks.read();
        }

        dot_t dot = 0;
        dot_loop:
        for (int d = 0; d < KeyDim; ++d) {
            #pragma HLS UNROLL
            const qk_t kv = (j == i) ? krow.v[d] : kbuf[j][d];
            dot += qrow.v[d] * kv;
        }

        score_fifo.write(dot.to_float() * scale);

        if (j == i) {                  // end of row: store the new key
            for (int d = 0; d < KeyDim; ++d) {
                #pragma HLS UNROLL
                kbuf[i][d] = krow.v[d];
            }
            ++i;
            j = 0;
        } else {
            ++j;
        }
    }
}

// ---------------------------------------------------------------- row max
static void buffer_rows(hls::stream<float>& scores,
                        hls::stream<float>& even_rows,
                        hls::stream<float>& odd_rows,
                        hls::stream<float>& peaks) {
    #pragma HLS INLINE off
    int i = 0, j = 0;
    float peak = 0;

    flat_buffer:
    for (int n = 0; n < Pairs; ++n) {
        #pragma HLS PIPELINE II=1
        const float score = scores.read();

        if ((i & 1) == 0) even_rows.write(score);
        else              odd_rows.write(score);

        const float new_peak = (j == 0 || score > peak) ? score : peak;
        peak = new_peak;

        if (j == i) {
            peaks.write(new_peak);
            ++i;
            j = 0;
        } else {
            ++j;
        }
    }
}

// ---------------------------------------------------------------- exp + sum
static void produce_weights(hls::stream<float>& even_rows,
                            hls::stream<float>& odd_rows,
                            hls::stream<float>& peaks,
                            hls::stream<float>& numerators,
                            hls::stream<float>& denominators) {
    #pragma HLS INLINE off
    int i = 0, j = 0;
    float peak = 0;
    sum_t sum = 0;

    flat_weights:
    for (int n = 0; n < Pairs; ++n) {
        #pragma HLS PIPELINE II=1
        if (j == 0) {
            peak = peaks.read();
            sum = 0;
        }

        const float score = ((i & 1) == 0) ? even_rows.read() : odd_rows.read();
        const float weight = hls::expf(score - peak);
        numerators.write(weight);
        sum += sum_t(weight);

        if (j == i) {
            denominators.write(sum.to_float());
            ++i;
            j = 0;
        } else {
            ++j;
        }
    }
}

// ---------------------------------------------------------------- normalize
static void normalize_weights(hls::stream<float>& numerators,
                              hls::stream<float>& denominators,
                              hls::stream<float>& weight_fifo) {
    #pragma HLS INLINE off
    int i = 0, j = 0;
    float denominator = 1.0f;

    flat_normalization:
    for (int n = 0; n < Pairs; ++n) {
        #pragma HLS PIPELINE II=1
        if (j == 0)
            denominator = denominators.read();
        weight_fifo.write(numerators.read() / denominator);
        if (j == i) {
            ++i;
            j = 0;
        } else {
            ++j;
        }
    }
}

// ---------------------------------------------------------------- weights * V
static void consume_weights(hls::stream<float>& weight_fifo,
                            hls::stream<row_t>& vs,
                            hls::stream<row_t>& rows) {
    #pragma HLS INLINE off
    int i = 0, j = 0;

    acc_t acc[ValueDim];
    #pragma HLS ARRAY_PARTITION variable=acc complete dim=1

    row_t vrow;                        // newest value row
    float vbuf[Tokens][ValueDim];      // values of previous tokens
    #pragma HLS ARRAY_PARTITION variable=vbuf complete dim=2
    #pragma HLS BIND_STORAGE variable=vbuf type=ram_2p impl=lutram

    flat_consume:
    for (int n = 0; n < Pairs; ++n) {
        #pragma HLS PIPELINE II=1
        //#pragma HLS DEPENDENCE variable=vbuf inter false

        if (j == 0) vrow = vs.read();

        const float weight = weight_fifo.read();

        for (int c = 0; c < ValueDim; ++c) {
            #pragma HLS UNROLL
            const float vv = (j == i) ? vrow.v[c] : vbuf[j][c];
            const acc_t prod = acc_t(weight * vv);
            acc[c] = (j == 0) ? prod : acc_t(acc[c] + prod);
        }

        if (j == i) {
            row_t r;
            for (int c = 0; c < ValueDim; ++c) {
                #pragma HLS UNROLL
                r.v[c] = acc[c].to_float();
                vbuf[i][c] = vrow.v[c];
            }
            rows.write(r);
            ++i;
            j = 0;
        } else {
            ++j;
        }
    }
}

// ---------------------------------------------------------------- output
static void write_out(hls::stream<row_t>& rows, float out[ValueSize]) {
    #pragma HLS INLINE off
    for (int i = 0; i < Tokens; ++i) {
        const row_t r = rows.read();
        for (int c = 0; c < ValueDim; ++c) {
            #pragma HLS PIPELINE II=1
            out[i * ValueDim + c] = r.v[c];
        }
    }
}

// ---------------------------------------------------------------- dataflow
static void attention_dataflow(const float q[QuerySize],
                               const float k[QuerySize],
                               const float v[ValueSize],
                               float out[ValueSize]) {
    #pragma HLS INLINE off
    #pragma HLS DATAFLOW

    hls::stream<qrow_t> q_s("q_s"), k_s("k_s");
    hls::stream<row_t>  v_s("v_s");
    #pragma HLS STREAM variable=q_s depth=8
    #pragma HLS STREAM variable=k_s depth=8
    #pragma HLS STREAM variable=v_s depth=8

    hls::stream<float> score_fifo("score_fifo");
    hls::stream<float> weight_fifo("weight_fifo");
    #pragma HLS STREAM variable=score_fifo depth=24
    #pragma HLS STREAM variable=weight_fifo depth=16

    hls::stream<float> even_rows("even_rows");
    hls::stream<float> odd_rows("odd_rows");
    hls::stream<float> peaks("peaks");
    #pragma HLS STREAM variable=even_rows depth=2*Tokens
    #pragma HLS STREAM variable=odd_rows depth=2*Tokens
    #pragma HLS STREAM variable=peaks depth=2

    hls::stream<float> numerators("numerators");
    hls::stream<float> denominators("denominators");
    #pragma HLS STREAM variable=numerators depth=2*Tokens
    #pragma HLS STREAM variable=denominators depth=4

    hls::stream<row_t> rows("rows");
    #pragma HLS STREAM variable=rows depth=4

    load_q(q, q_s);
    load_k(k, k_s);
    load_v(v, v_s);
    produce_scores(q_s, k_s, score_fifo);
    buffer_rows(score_fifo, even_rows, odd_rows, peaks);
    produce_weights(even_rows, odd_rows, peaks, numerators, denominators);
    normalize_weights(numerators, denominators, weight_fifo);
    consume_weights(weight_fifo, v_s, rows);
    write_out(rows, out);
}

// ---------------------------------------------------------------- top
void fast_self_attention(const float q[QuerySize], const float k[QuerySize],
                  const float v[ValueSize], float out[ValueSize]) {
#pragma HLS INTERFACE m_axi port=q   offset=slave bundle=gmem0 depth=QuerySize
#pragma HLS INTERFACE m_axi port=k   offset=slave bundle=gmem1 depth=QuerySize
#pragma HLS INTERFACE m_axi port=v   offset=slave bundle=gmem2 depth=ValueSize
#pragma HLS INTERFACE m_axi port=out offset=slave bundle=gmem3 depth=ValueSize
#pragma HLS INTERFACE s_axilite port=q      bundle=control
#pragma HLS INTERFACE s_axilite port=k      bundle=control
#pragma HLS INTERFACE s_axilite port=v      bundle=control
#pragma HLS INTERFACE s_axilite port=out    bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control

    attention_dataflow(q, k, v, out);
}
