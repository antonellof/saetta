// DeepSeek-V4.1-Flash routed-expert kernel source (see dsv41_moe.h).
#include "dsv41_moe.h"

#include <stdio.h>

#include "dsv41_ref_iq.h"

const char dsv41_moe_src[] = {
#embed "kernels/dsv41_iq_grids.metal"
    , '\n',
#embed "kernels/dsv41_moe.metal"
    , 0};

bool dsv41_moe_kernel(uint32_t type, const char *which, bool t1, char *buf, size_t cap) {
    const char *n = dsv41_iq_name(type);
    if (!n) return false;
    const int w = snprintf(buf, cap, "dsv41_%s_%s%s", which, n, t1 ? "_t1" : "");
    return w > 0 && (size_t)w < cap;
}

size_t dsv41_moe_expert_bytes(uint32_t type, bool down) {
    const size_t bb = dsv41_iq_block_bytes(type);
    return down ? (size_t)DSV41_MOE_DIM * (DSV41_MOE_INTER / 256) * bb : (size_t)DSV41_MOE_INTER * (DSV41_MOE_DIM / 256) * bb;
}
