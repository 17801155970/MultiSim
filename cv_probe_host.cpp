#include <acl/acl.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" void launch_cv_probe(void* stream, uint8_t* a, uint8_t* b, uint8_t* residual,
                                uint8_t* tmp, uint8_t* out, int tiles, int op, int blocks);

constexpr int M = 128, K = 128, N = 64;
constexpr int TILES = 4;
constexpr int MAX_BLOCKS = 28;
constexpr int MAX_TILES = MAX_BLOCKS * TILES;
constexpr int OUT_ELEMS = M * N;
const char* NAMES[] = {"cv_mm_add", "cv_mm_relu", "cv_mm_sigmoid", "cv_mm_tanh", "cv_mm_silu"};

static float h2f(unsigned short h) {
    unsigned int sign = (h >> 15) & 1;
    unsigned int exp = (h >> 10) & 0x1f;
    unsigned int mant = h & 0x3ff;
    unsigned int bits;
    if (exp == 0) {
        if (mant == 0) bits = sign << 31;
        else {
            int e = -14;
            while (!(mant & 0x400)) { mant <<= 1; e--; }
            mant &= 0x3ff;
            bits = (sign << 31) | ((e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = (sign << 31) | 0x7f800000u | (mant << 13);
    } else {
        bits = (sign << 31) | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

#define CHECK(x) do { auto rc = (x); if (rc) { \
    fprintf(stderr, "line %d rc %d\n", __LINE__, int(rc)); return 2; } } while (0)

int main(int argc, char** argv) {
    int dev = argc > 1 ? atoi(argv[1]) : 2;
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(dev));
    aclrtStream s;
    aclrtEvent e0, e1;
    CHECK(aclrtCreateStream(&s));
    CHECK(aclrtCreateEvent(&e0));
    CHECK(aclrtCreateEvent(&e1));
    const size_t a_bytes = size_t(MAX_TILES) * M * K * 2;
    const size_t b_bytes = size_t(MAX_TILES) * K * N * 2;
    const size_t f_bytes = size_t(MAX_TILES) * OUT_ELEMS * 4;
    void *da, *db, *dr, *dt, *do_;
    CHECK(aclrtMalloc(&da, a_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&db, b_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dr, f_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&dt, f_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    CHECK(aclrtMalloc(&do_, f_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    std::vector<unsigned short> ha(size_t(MAX_TILES) * M * K);
    std::vector<unsigned short> hb(size_t(MAX_TILES) * K * N);
    std::vector<float> hr(size_t(MAX_TILES) * OUT_ELEMS);
    for (int gt = 0; gt < MAX_TILES; gt++) {
        for (int j = 0; j < M * K; j++) {
            int row = (j / 16) % M;
            int col = (j / (16 * M)) * 16 + j % 16;
            ha[size_t(gt) * M * K + j] = ((row + col) % 3 == 0) ? 0x4000 : 0x3c00;
        }
        for (int j = 0; j < K * N; j++) {
            int row = (j / 16) % K;
            int col = (j / (16 * K)) * 16 + j % 16;
            hb[size_t(gt) * K * N + j] = ((row + col) % 5 == 0) ? 0x4000 : 0x3c00;
        }
        for (int i = 0; i < OUT_ELEMS; i++)
            hr[size_t(gt) * OUT_ELEMS + i] = float((i % 17) - 8) * 0.01f;
    }
    CHECK(aclrtMemcpy(da, a_bytes, ha.data(), a_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(db, b_bytes, hb.data(), b_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK(aclrtMemcpy(dr, f_bytes, hr.data(), f_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // Reference for tile 0. All tiles use the same generator, so this reference
    // applies to every tile and every block.
    std::vector<float> gemm(OUT_ELEMS), expected[5];
    int lut[3][5] = {};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 5; j++)
            for (int l = 0; l < K; l++)
                lut[i][j] += (1 + ((i + l) % 3 == 0)) * (1 + ((j + l) % 5 == 0));
    for (int row = 0; row < M; row++) {
        for (int col = 0; col < N; col++) {
            gemm[row * N + col] = float(lut[(row % 3)][col % 5]);
        }
    }
    for (int op = 0; op < 5; op++) {
        expected[op].resize(OUT_ELEMS);
        for (int i = 0; i < OUT_ELEMS; i++) {
            float x = gemm[i];
            float r = hr[i];
            if (op == 0) expected[op][i] = x + r;
            else if (op == 1) expected[op][i] = x > 0 ? x : 0;
            else if (op == 2) expected[op][i] = 1.f / (1.f + std::exp(-x));
            else if (op == 3) expected[op][i] = std::tanh(x);
            else expected[op][i] = x / (1.f + std::exp(-x));
        }
    }

    FILE* ft = fopen("cv_measured.csv", "w");
    FILE* fv = fopen("cv_validation.csv", "w");
    if (!ft || !fv) return 3;
    fprintf(ft, "op,blocks,tiles,sample,us\n");
    fprintf(fv, "op,blocks,checked_block,max_abs_err,max_rel_err\n");
    std::vector<float> out(OUT_ELEMS);
    for (int op = 0; op < 5; op++) {
        for (int blocks : {1, 8, 28}) {
            for (int t = -5; t < 21; t++) {
                CHECK(aclrtRecordEvent(e0, s));
                launch_cv_probe(s, (uint8_t*)da, (uint8_t*)db, (uint8_t*)dr,
                                (uint8_t*)dt, (uint8_t*)do_, TILES, op, blocks);
                CHECK(aclrtRecordEvent(e1, s));
                CHECK(aclrtSynchronizeStream(s));
                float ms = 0;
                CHECK(aclrtEventElapsedTime(&ms, e0, e1));
                if (t >= 0)
                    fprintf(ft, "%s,%d,%d,%d,%.6f\n", NAMES[op], blocks, TILES, t, ms * 1000.f);
                CHECK(aclrtResetEvent(e0, s));
                CHECK(aclrtResetEvent(e1, s));
            }
            int checks[2] = {0, blocks - 1};
            int nchecks = blocks > 1 ? 2 : 1;
            for (int ci = 0; ci < nchecks; ci++) {
                int bcheck = checks[ci];
                long long off = (long long)(bcheck * TILES) * OUT_ELEMS;
                CHECK(aclrtMemcpy(out.data(), out.size() * 4, (char*)do_ + off * 4,
                                  out.size() * 4, ACL_MEMCPY_DEVICE_TO_HOST));
                double max_abs = 0, max_rel = 0;
                for (int i = 0; i < OUT_ELEMS; i++) {
                    double e = std::abs(double(out[i]) - double(expected[op][i]));
                    max_abs = std::max(max_abs, e);
                    max_rel = std::max(max_rel, e / std::max(1e-6, std::abs(double(expected[op][i]))));
                }
                fprintf(fv, "%s,%d,%d,%.6g,%.6g\n", NAMES[op], blocks, bcheck, max_abs, max_rel);
            }
        }
    }
    fclose(ft);
    fclose(fv);
    CHECK(aclrtFree(do_));
    CHECK(aclrtFree(dt));
    CHECK(aclrtFree(dr));
    CHECK(aclrtFree(db));
    CHECK(aclrtFree(da));
    CHECK(aclrtDestroyEvent(e1));
    CHECK(aclrtDestroyEvent(e0));
    CHECK(aclrtDestroyStream(s));
    CHECK(aclrtResetDevice(dev));
    CHECK(aclFinalize());
    return 0;
}
