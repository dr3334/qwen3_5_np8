#pragma once
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>

// CLI 1.9.2 测试入口专用。仍由原版 ScopePerformancer 操作 PowerHAL。
// 使用单调时钟和单个有界锁，续期只在有推理任务时发生。无后台保活。
template<class Lock, class Clock = std::chrono::steady_clock>
class Q35PowerWindow {
    using Time = typename Clock::time_point;
    using Millis = std::chrono::milliseconds;
    std::optional<Lock> lock;
    const unsigned duration;
    const unsigned interval;
    const Time start = Clock::now();
    Time acquired = start;
    unsigned sequence = 0;

    static unsigned setting(const char* key, unsigned fallback) {
        const char* s = std::getenv(key);
        if (!s) return fallback;
        const char* end = s;
        while (*end) ++end;
        unsigned result = 0;
        auto parsed = std::from_chars(s, end, result);
        if (parsed.ec != std::errc{} || parsed.ptr != end || result > 120000) {
            std::fprintf(stderr, "ERROR invalid %s\n", key);
            std::exit(2);
        }
        return result;
    }
    static long long ms(Time a, Time b) {
        return std::chrono::duration_cast<Millis>(a - b).count();
    }
    void acquire(const char* where) {
        // optional::emplace 先析构旧对象，再构造新锁，主程序退出时自动释放。
        acquired = Clock::now();
        lock.emplace(duration);
        std::fprintf(stderr, "Q35_POWER seq=%u request_ms=%u renew_ms=%u elapsed_ms=%lld cost_us=%lld where=%s\n",
                     ++sequence, duration, interval, ms(acquired, start),
                     (long long)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-acquired).count(), where);
    }
public:
    Q35PowerWindow() : duration(setting("Q35_POWERHAL_MS", 30000)),
                       interval(setting("Q35_POWERHAL_RENEW_MS", 0)) {
        if (duration < 1000 || (interval && (interval < 1000 || interval >= duration))) {
            std::fprintf(stderr, "ERROR PowerHAL requires 1000..120000 ms and renew=0 or 1000..duration-1\n");
            std::exit(2);
        }
        acquire("entry");
    }
    Q35PowerWindow(const Q35PowerWindow&) = delete;
    Q35PowerWindow& operator=(const Q35PowerWindow&) = delete;
    void check(const char* where) {
        if (interval && ms(Clock::now(), acquired) >= interval) acquire(where);
    }
    void request() {
        check("request");
        const auto now = Clock::now();
        std::fprintf(stderr, "Q35_REQUEST elapsed_ms=%lld age_ms=%lld seq=%u\n",
                     ms(now, start), ms(now, acquired), sequence);
    }
};
