// CPU-phase threading for --threads N, shared by the host code of metal-lab and
// cuda-lab (never included by GPU code). Each thread writes only the spans whose
// slot falls in its own slot range, so no memory is written by two threads and the
// state is bit-identical for every N. Range edges are multiples of align_slots: with
// align_slots = hmab_align_slots(span, page) no tracking page is written by two
// threads, so write-fault counts stay deterministic.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

// Slots per alignment unit, so that a range edge s satisfies s * span % page == 0.
inline uint32_t hmab_align_slots(size_t span, size_t page) {
    return (uint32_t)(page / std::gcd(span, page));
}

// Slot range [lo, hi) of part t out of n.
inline void hmab_part_range(uint32_t t, uint32_t n, uint32_t slots, uint32_t align_slots, uint32_t* lo, uint32_t* hi) {
    auto edge = [&](uint32_t k) -> uint32_t {
        if (k == 0) return 0;
        if (k >= n) return slots;
        uint64_t e = (uint64_t)slots * k / n;
        return (uint32_t)(e - e % align_slots);
    };
    *lo = edge(t);
    *hi = edge(t + 1);
}

// Persistent workers: run(fn) calls fn(t) for every t in [0, size()) and returns when
// all calls are done; the caller runs t = 0 itself. Workers sleep on a condition
// variable between calls, so an idle pool costs nothing while the GPU works.
class HmabPool {
public:
    explicit HmabPool(unsigned n) : n_(n ? n : 1) {
        for (unsigned t = 1; t < n_; ++t) workers_.emplace_back([this, t] { loop(t); });
    }
    ~HmabPool() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_ = true;
        }
        start_.notify_all();
        for (auto& w : workers_) w.join();
    }
    HmabPool(const HmabPool&) = delete;
    HmabPool& operator=(const HmabPool&) = delete;

    unsigned size() const { return n_; }

    void run(const std::function<void(unsigned)>& fn) {
        if (n_ == 1) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(m_);
            job_ = &fn;
            pending_ = n_ - 1;
            ++generation_;
        }
        start_.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lock(m_);
        done_.wait(lock, [this] { return pending_ == 0; });
        job_ = nullptr;
    }

private:
    void loop(unsigned t) {
        uint64_t seen = 0;
        for (;;) {
            const std::function<void(unsigned)>* job;
            {
                std::unique_lock<std::mutex> lock(m_);
                start_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
                job = job_;
            }
            (*job)(t);
            std::lock_guard<std::mutex> lock(m_);
            if (--pending_ == 0) done_.notify_one();
        }
    }

    unsigned n_;
    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable start_, done_;
    const std::function<void(unsigned)>* job_ = nullptr;
    unsigned pending_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};
