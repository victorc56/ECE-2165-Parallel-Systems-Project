// decision_tree_hls.cpp
//
// Vitis HLS wrapper around the shared decision tree kernel. The synthesizable
// top function is `predict_top`; the kernel body lives in the shared header
// so the OpenMP build compiles the exact same descent code.
//
// No HLS pragmas are added here — this is the unoptimized baseline. The
// optimized version would add PIPELINE on the descent loop, ARRAY_PARTITION
// on the tree array, and swap feature_t for ap_fixed.

#include "decision_tree_kernel.hpp"

// ---------------------------------------------------------------------------
// HLS top function. Thin wrapper around predict() so the synthesis target
// has a clear, named entry point. Argument shape is identical to the
// kernel — HLS will infer the interface (typically ap_memory for the tree
// and ap_memory or ap_fifo for the features depending on the directives
// you add later).
// ---------------------------------------------------------------------------
label_t predict_top(const TreeNode tree[MAX_NODES],
                    const feature_t features[N_FEATURES]) {
    return predict(tree, features);
}

// ---------------------------------------------------------------------------
// Host-side testbench. Excluded from synthesis via __SYNTHESIS__.
// ---------------------------------------------------------------------------
#ifndef __SYNTHESIS__
#include <cstdio>

int main() {
    TreeNode tree[MAX_NODES] = {
        /* 0 */ {  0, 5.0f, 1, 4, 0 },
        /* 1 */ {  1, 3.0f, 2, 3, 0 },
        /* 2 */ { -1, 0.0f, 0, 0, 0 },
        /* 3 */ { -1, 0.0f, 0, 0, 1 },
        /* 4 */ { -1, 0.0f, 0, 0, 1 }
    };

    feature_t inputs[][N_FEATURES] = {
        { 4.0f, 2.0f, 0.0f, 0.0f },
        { 4.0f, 4.0f, 0.0f, 0.0f },
        { 6.0f, 9.0f, 0.0f, 0.0f }
    };

    for (int i = 0; i < 3; i++) {
        printf("input %d -> class %d\n", i, (int)predict_top(tree, inputs[i]));
    }
    return 0;
}
#endif