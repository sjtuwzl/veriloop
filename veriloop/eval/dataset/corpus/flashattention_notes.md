# FlashAttention & FlashAttention-2 (Paper Notes)

## 1 IO-Aware Exact Attention (FlashAttention-1)
Standard attention materializes the N x N attention matrix in GPU HBM, making it memory-bandwidth bound.
FlashAttention uses tiling and online softmax recomputation in fast on-chip SRAM, reducing HBM accesses from `O(N^2)` to `O(N^2 * d^2 / M)` while producing exact outputs.

## 2 Parallelism & Warp Partitioning (FlashAttention-2)
FlashAttention-2 achieves roughly 2x speedup over FlashAttention-1 by:
1. Reducing non-matmul FLOPs;
2. Parallelizing across the sequence length dimension in addition to batch and heads;
3. Partitioning warps across Q instead of K/V to avoid shared memory synchronization.
