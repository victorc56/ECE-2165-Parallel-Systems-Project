// decision_tree_kernel.hpp
//
// Shared decision tree inference kernel. The single-example predict()
// function is target-agnostic and is consumed by both:
//
//   - decision_tree_hls.cpp   (Vitis HLS top function wrapper)
//   - decision_tree_omp.cpp   (OpenMP batched driver)
//
// The kernel itself is written to the intersection of constraints from
// both targets:
//   - HLS:    no recursion, no dynamic memory, no STL, bounded loops,
//             fixed-size arrays, index-based child references.
//   - OpenMP: no global mutable state, no false sharing, reentrant so
//             multiple threads can call it concurrently on disjoint inputs.
//
// Both constraints happen to push toward the same implementation: a pure
// function operating on a const tree and a const feature vector, returning
// a label by value. That is the contract this header defines.

#ifndef DECISION_TREE_KERNEL_HPP
#define DECISION_TREE_KERNEL_HPP

#include <cstdint>

// ---------------------------------------------------------------------------
// Compile-time configuration. Both targets must agree on these so that the
// serialized tree from training is interpreted identically on either side.
// In a real deployment these would be generated from the trained model.
// ---------------------------------------------------------------------------
constexpr int MAX_NODES  = 32;
constexpr int MAX_DEPTH  = 8;
constexpr int N_FEATURES = 4;

// ---------------------------------------------------------------------------
// Types. Kept as plain C types so the same header compiles under both g++
// (for OpenMP) and the Vitis HLS frontend without modification. For the
// final FPGA build you would typedef feature_t to ap_fixed<W,I> in a
// target-specific shim; the kernel body does not change.
// ---------------------------------------------------------------------------
typedef float   feature_t;
typedef int8_t  label_t;
typedef int16_t node_idx_t;
typedef int8_t  feat_idx_t;

// ---------------------------------------------------------------------------
// Tree node. Stored in a flat array; children are referenced by index.
// Leaves are flagged by feature_idx == -1, in which case `prediction` is
// the answer and threshold/left/right are unused.
// ---------------------------------------------------------------------------
struct TreeNode {
    feat_idx_t feature_idx;
    feature_t  threshold;
    node_idx_t left;
    node_idx_t right;
    label_t    prediction;
};

// ---------------------------------------------------------------------------
// Single-example inference kernel.
//
// This is the only piece of computation shared between both targets. It is
// a pure function: no I/O, no allocation, no global state, no exceptions.
// Both HLS and OpenMP wrap calls to this function rather than reimplementing
// the descent — that way the benchmark measures the *driver* (parallelism,
// memory layout, dispatch overhead) and not differences in the inner loop.
//
// Marked `inline` so the OpenMP build can fully inline it into the batched
// loop. HLS ignores the qualifier and treats this as the synthesizable body
// of whatever top function calls it.
// ---------------------------------------------------------------------------
inline label_t predict(const TreeNode tree[MAX_NODES],
                       const feature_t features[N_FEATURES]) {
    node_idx_t node_idx = 0;

    for (int d = 0; d < MAX_DEPTH; d++) {
        TreeNode node = tree[node_idx];

        if (node.feature_idx < 0) {
            return node.prediction;
        }

        if (features[node.feature_idx] <= node.threshold) {
            node_idx = node.left;
        } else {
            node_idx = node.right;
        }
    }

    return tree[node_idx].prediction;
}

#endif