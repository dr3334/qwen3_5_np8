// 主机可控时钟测试。只检查窗口行为，不把模拟锁当作设备数据。
#include "power_window.h"
#include <cassert>
#include <vector>

struct Clock {
    using time_point = std::chrono::steady_clock::time_point;
    static inline long long ticks = 0;
    static time_point now() { return time_point(std::chrono::milliseconds(ticks)); }
};

struct Lock {
    static inline std::vector<int> events;
    static inline int active = 0;
    explicit Lock(unsigned ms) { assert(!active); active = ms; events.push_back(active); }
    ~Lock() { assert(active); events.push_back(-active); active = 0; }
};

using Window = Q35PowerWindow<Lock, Clock>;

int main(int argc, char**) {
    if (argc != 1) { Window w; return 0; }
    unsetenv("Q35_POWERHAL_MS");
    unsetenv("Q35_POWERHAL_RENEW_MS");
    { Window w; Clock::ticks += 33000; w.request(); }
    assert((Lock::events == std::vector<int>{30000,-30000}));
    Lock::events.clear();
    setenv("Q35_POWERHAL_MS", "120000", 1);
    { Window w; Clock::ticks += 33000; w.request(); Clock::ticks += 100000; w.check("decode"); }
    assert((Lock::events == std::vector<int>{120000,-120000}));
    Lock::events.clear();
    setenv("Q35_POWERHAL_MS", "30000", 1);
    setenv("Q35_POWERHAL_RENEW_MS", "25000", 1);
    {
        Window w;
        Clock::ticks += 24999;
        w.check("prefill");
        assert(Lock::events.size() == 1);
        Clock::ticks += 1;
        w.request();
        Clock::ticks += 25001;
        w.check("decode");
        Clock::ticks += 150000;
        w.check("prefill");
    }
    assert((Lock::events == std::vector<int>{30000,-30000,30000,-30000,30000,-30000,30000,-30000}));
    assert(!Lock::active);
}
