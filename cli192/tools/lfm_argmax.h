#pragma once
#include <arm_neon.h>
#include <cstdint>
#include <cstddef>
#include <cstdlib>

// Titan 1 ARM64，64402 个 INT16 有效分数。单遍分块求最大值，平分保留最小索引。
inline size_t lfm_argmax(const int16_t* a, size_t n) {
    if (!n || n > 65535) std::abort();
    int16x8_t mx = vdupq_n_s16(INT16_MIN);
    uint16x8_t best = vdupq_n_u16(0xffff);
    uint16x8_t id = {0,1,2,3,4,5,6,7};
    size_t i = 0;
    for (; i+8 <= n; i+=8) {
        const auto v = vld1q_s16(a+i);
        const auto which = vcgtq_s16(v, mx);
        best = vbslq_u16(which, id, best);
        mx = vmaxq_s16(mx, v);
        id = vaddq_u16(id, vdupq_n_u16(8));
    }
    int16_t value = vmaxvq_s16(mx);
    size_t idx = vminvq_u16(vbslq_u16(vceqq_s16(mx, vdupq_n_s16(value)),best,vdupq_n_u16(0xffff)));
    if (idx == 65535) idx = 0;
    for (; i<n; ++i) if (a[i] > value) { idx=i; value=a[i]; }
    return idx;
}
