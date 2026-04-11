// decision_tree_scalar.cpp
//
// Single-core scalar baseline. No OpenMP, no HLS, no parallelism of any
// kind. Same shared kernel as the other two builds — the only thing this
// file changes is the driver loop, which runs sequentially on one thread.
//
// This is the "scalar floor" for the benchmark. Both the OpenMP build and
// the FPGA build should be reported as a speedup over this number, so all
// three implementations are measured against the same reference rather
// than against each other directly.
//
// Build: g++ -O2 decision_tree_scalar.cpp -o dt_scalar
// Run:   ./dt_scalar [batch_size]

#include "decision_tree_kernel.hpp"
#include <cstdio>
#include <cstdlib>
#include <chrono>

// ---------------------------------------------------------------------------
// Sequential batched inference. Identical structure to the OpenMP version
// minus the parallel-for pragma, so the only measured difference between
// the two is the parallelism itself.
// ---------------------------------------------------------------------------
void predict_batch(const TreeNode* tree,
                   const feature_t* X,
                   label_t* y,
                   int n) {
    for (int i = 0; i < n; i++) {
        y[i] = predict(tree, &X[i * N_FEATURES]);
    }
}

int main(int argc, char** argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : (1 << 20);

    TreeNode tree[MAX_NODES] = {
        /* 0 */ {  0, 5.0f, 1, 4, 0 },
        /* 1 */ {  1, 3.0f, 2, 3, 0 },
        /* 2 */ { -1, 0.0f, 0, 0, 0 },
        /* 3 */ { -1, 0.0f, 0, 0, 1 },
        /* 4 */ { -1, 0.0f, 0, 0, 1 }
    };

    feature_t* X = (feature_t*)malloc(sizeof(feature_t) * N * N_FEATURES);
    label_t*   y = (label_t*)  malloc(sizeof(label_t)   * N);

    // Sequential init — no NUMA concerns since everything runs on one core.
    for (int i = 0; i < N; i++) {
        for (int f = 0; f < N_FEATURES; f++) {
            X[i * N_FEATURES + f] = (feature_t)((i + f) % 10);
        }
        y[i] = 0;
    }

    auto t0 = std::chrono::steady_clock::now();
    predict_batch(tree, X, y, N);
    auto t1 = std::chrono::steady_clock::now();

    double secs = std::chrono::duration<double>(t1 - t0).count();
    double throughput = N / secs;
    printf("threads:    1 (scalar baseline)\n");
    printf("batch size: %d\n", N);
    printf("time:       %.6f s\n", secs);
    printf("throughput: %.2f Minf/s\n", throughput / 1e6);

    free(X);
    free(y);
    return 0;
}