#include "kernel_operator.h"
using namespace AscendC;

constexpr int M = 128, K = 128, N = 64;
constexpr int OUT_ELEMS = M * N;       // one GEMM tile
constexpr int HALF_ELEMS = OUT_ELEMS / 2; // one AIV half tile

__aicore__ inline void cv_activation(int op, LocalTensor<float>& y, LocalTensor<float>& x,
                                     LocalTensor<float>& r, LocalTensor<float>& u) {
    if (op == 0) {
        Add(y, x, r, HALF_ELEMS);
    } else if (op == 1) {
        Relu(y, x, HALF_ELEMS);
    } else if (op == 2) {
        Muls(u, x, -1.f, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Exp(u, u, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Adds(u, u, 1.f, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Reciprocal(y, u, HALF_ELEMS);
    } else if (op == 3) {
        Muls(u, x, -2.f, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Exp(u, u, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Adds(u, u, 1.f, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Reciprocal(y, u, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Muls(y, y, 2.f, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Adds(y, y, -1.f, HALF_ELEMS);
    } else {
        Muls(u, x, -1.f, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Exp(u, u, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Adds(u, u, 1.f, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        Div(y, x, u, HALF_ELEMS);
    }
}

extern "C" __global__ __aicore__ void cv_probe(GM_ADDR a, GM_ADDR b, GM_ADDR residual,
                                               GM_ADDR tmp, GM_ADDR out, int tiles, int op) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    int bid = GetBlockIdx();
#if defined(__DAV_C310_VEC__)
    bid /= GetSubBlockNum();
#endif
#if defined(__DAV_C310_CUBE__)
    GlobalTensor<half> A, B;
    GlobalTensor<float> C;
    LocalTensor<half> u{TPosition::A1, 0, M * K};
    LocalTensor<half> v{TPosition::B1, M * K * 2, K * N};
    LocalTensor<half> p{TPosition::A2, 0, M * K};
    LocalTensor<half> q{TPosition::B2, 0, K * N};
    LocalTensor<float> w{TPosition::CO1, 0, M * N};
    MmadParams mm{};
    mm.m = M; mm.n = N; mm.k = K;
    mm.cmatrixInitVal = true;
    static constexpr FixpipeConfig cfg{CO2Layout::ROW_MAJOR, true};
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> fp{};
    fp.mSize = fp.srcStride = M;
    fp.nSize = fp.dstStride = N;
    fp.params.ndNum = 1;
    fp.quantPre = QuantMode_t::NoQuant;
    LoadData2DParamsV2 ld{};
    ld.mStep = ld.srcStride = ld.dstStride = M / 16;
    ld.kStep = K / 16;
    for (int t = 0; t < tiles; t++) {
        int gt = bid * tiles + t;
        A.SetGlobalBuffer((__gm__ half*)a + gt * M * K);
        B.SetGlobalBuffer((__gm__ half*)b + gt * K * N);
        C.SetGlobalBuffer((__gm__ float*)tmp + gt * M * N);
        DataCopy(u, A, M * K);
        DataCopy(v, B, K * N);
        PipeBarrier<PIPE_ALL>();
        LoadData(p, u, ld);
        LoadData2DParamsV2 ldb = ld;
        ldb.mStep = ldb.srcStride = K / 16;
        ldb.kStep = ldb.dstStride = N / 16;
        ldb.ifTranspose = true;
        LoadData(q, v, ldb);
        PipeBarrier<PIPE_ALL>();
        Mmad(w, p, q, mm);
        PipeBarrier<PIPE_ALL>();
        Fixpipe<float, float, cfg>(C, w, fp);
        PipeBarrier<PIPE_ALL>();
    }
    CrossCoreSetFlag<4, PIPE_FIX>(1);
    CrossCoreSetFlag<4, PIPE_FIX>(17);
#elif defined(__DAV_C310_VEC__)
    int sub = GetSubBlockIdx();
    if (sub == 0) CrossCoreWaitFlag<4, PIPE_MTE2>(1);
    else CrossCoreWaitFlag<4, PIPE_MTE2>(17);
    GlobalTensor<float> C, R, Y;
    LocalTensor<float> x{TPosition::VECCALC, 0, HALF_ELEMS};
    LocalTensor<float> r{TPosition::VECCALC, HALF_ELEMS * 4, HALF_ELEMS};
    LocalTensor<float> y{TPosition::VECCALC, 2 * HALF_ELEMS * 4, HALF_ELEMS};
    LocalTensor<float> u{TPosition::VECCALC, 3 * HALF_ELEMS * 4, HALF_ELEMS};
    for (int t = 0; t < tiles; t++) {
        int gt = bid * tiles + t;
        int off = gt * M * N + sub * HALF_ELEMS;
        C.SetGlobalBuffer((__gm__ float*)tmp + off);
        R.SetGlobalBuffer((__gm__ float*)residual + off);
        Y.SetGlobalBuffer((__gm__ float*)out + off);
        DataCopy(x, C, HALF_ELEMS);
        if (op == 0) DataCopy(r, R, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
        cv_activation(op, y, x, r, u);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Y, y, HALF_ELEMS);
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

extern "C" void launch_cv_probe(void* stream, uint8_t* a, uint8_t* b, uint8_t* residual,
                                uint8_t* tmp, uint8_t* out, int tiles, int op, int blocks) {
    cv_probe<<<blocks, nullptr, stream>>>(a, b, residual, tmp, out, tiles, op);
}
