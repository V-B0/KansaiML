// Q1's standalone build of Kansai's quantizer (backend/cpu/src/KQuantize.cpp), so that it can be compiled for
// another instruction set, compiler setting or machine. Reads float16 rows straight from a file at an offset,
// widens them exactly to float32, quantizes, and appends the bytes to OUT.
//   q1_harness FMT FILE OFFSET ROWS COLS OUT        FMT: q4k q5k q6k q80
#include "kansai/backend/cpu/KQuant.hpp"
#include "kansai/backend/cpu/Cast.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
namespace kan::cpu {
int64_t kquant_block_bytes(QFormat f) { return f == QFormat::Q4K ? 144 : f == QFormat::Q5K ? 176 : f == QFormat::Q6K ? 210 : 34; }
}
using namespace kan::cpu;
int main(int argc, char** argv) {
    if (argc != 7) { std::fprintf(stderr, "usage: q1_harness FMT FILE OFFSET ROWS COLS OUT\n"); return 2; }
    QFormat f = !std::strcmp(argv[1], "q4k") ? QFormat::Q4K : !std::strcmp(argv[1], "q5k") ? QFormat::Q5K : !std::strcmp(argv[1], "q6k") ? QFormat::Q6K : QFormat::Q80;
    long long off = std::atoll(argv[3]);
    long rows = std::atol(argv[4]), cols = std::atol(argv[5]);
    long blk = f == QFormat::Q80 ? 32 : 256, rb = cols / blk * kquant_block_bytes(f);
    FILE* in = std::fopen(argv[2], "rb");
    FILE* out = std::fopen(argv[6], "ab");
    if (!in || !out || fseeko(in, off, SEEK_SET)) { std::fprintf(stderr, "can't open\n"); return 1; }
    std::vector<uint16_t> h(cols);
    std::vector<float> x(cols);
    std::vector<uint8_t> y(rb);
    for (long r = 0; r < rows; ++r) {
        if (std::fread(h.data(), 2, cols, in) != static_cast<size_t>(cols)) { std::fprintf(stderr, "short input\n"); return 1; }
        for (long c = 0; c < cols; ++c) x[c] = f16_to_f32_soft(h[c]);
        kquant_quantize_row(f, x.data(), cols, y.data());
        std::fwrite(y.data(), 1, rb, out);
    }
    std::fclose(in);
    std::fclose(out);
    return 0;
}
