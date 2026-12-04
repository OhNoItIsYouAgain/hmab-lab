// Contiguous runs of the slots written in a round, for --upload spans and gather, shared by
// the host code of metal-lab and cuda-lab (never included by GPU code). Built without a
// sort: one bit per slot, then a scan of the bitmap. The runs are exactly those of the
// sorted, de-duplicated and merged slot list (ascending, maximal), so both labs and the
// earlier sort-based builder produce the same ranges and the same copy commands.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct HmabSlotRun {
    uint32_t first;  // first slot of the run
    uint32_t count;  // number of consecutive written slots
};

class HmabSlotRuns {
public:
    explicit HmabSlotRuns(uint32_t slots) : bits_((slots + 63) / 64, 0) {}

    // written[0..n) may repeat slots and come in any order. The bitmap is all zero
    // again when build() returns.
    const std::vector<HmabSlotRun>& build(const uint32_t* written, size_t n) {
        runs_.clear();
        for (size_t i = 0; i < n; ++i) bits_[written[i] >> 6] |= 1ull << (written[i] & 63);
        uint32_t start = 0;
        uint64_t open = 0;  // 1 while a run continues from the previous word
        for (size_t w = 0; w < bits_.size(); ++w) {
            uint64_t b = bits_[w];
            // Bit k of edges is set where slot w*64+k differs from the slot before it:
            // a run starts there if the bit of b is set, and ends there if it is clear.
            uint64_t edges = b ^ ((b << 1) | open);
            while (edges) {
                uint32_t k = ctz64(edges);
                edges &= edges - 1;
                uint32_t s = (uint32_t)(w * 64 + k);
                if ((b >> k) & 1) start = s;
                else runs_.push_back({start, s - start});
            }
            open = b >> 63;
            bits_[w] = 0;
        }
        // Bits past the last slot are never set, so a run still open here ends at the
        // last slot, which is then the last bit of the last word.
        if (open) runs_.push_back({start, (uint32_t)(bits_.size() * 64) - start});
        return runs_;
    }

private:
    // Index of the lowest set bit of x != 0; portable (C++17, no compiler intrinsics).
    static uint32_t ctz64(uint64_t x) {
        static const uint8_t kDeBruijn[64] = {
            0,  1,  2,  53, 3,  7,  54, 27, 4,  38, 41, 8,  34, 55, 48, 28,
            62, 5,  39, 46, 44, 42, 22, 9,  24, 35, 59, 56, 49, 18, 29, 11,
            63, 52, 6,  26, 37, 40, 33, 47, 61, 45, 43, 21, 23, 58, 17, 10,
            51, 25, 36, 32, 60, 20, 57, 16, 50, 31, 19, 15, 30, 14, 13, 12};
        return kDeBruijn[((x & (0 - x)) * 0x022FDD63CC95386Dull) >> 58];
    }

    std::vector<uint64_t> bits_;
    std::vector<HmabSlotRun> runs_;
};
