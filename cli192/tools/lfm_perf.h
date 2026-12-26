#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdint>

// 诊断版汇总到进程退出，避免在每个 token 内打印。CPU 墙钟包含等待。
struct LfmPerf {
    unsigned long long ns = 0, count = 0;
    const char* label;
    explicit LfmPerf(const char* tag) : label(tag) {}
    ~LfmPerf() {
        if (count) std::fprintf(stderr, "LFM_PERF %s %llu %llu\n", label, count, ns);
    }
};
struct LfmTimer {
    using Clock = std::chrono::steady_clock;
    LfmPerf* stat;
    Clock::time_point begin;
    explicit LfmTimer(LfmPerf* target) : stat(target) { if (stat) begin = Clock::now(); }
    ~LfmTimer() {
        if (stat) {
            stat->ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
            ++stat->count;
        }
    }
};
#define LFM_TIMER(tag, condition) static LfmPerf perf_##tag(#tag); \
    LfmTimer timer_##tag((condition) ? &perf_##tag : nullptr);
