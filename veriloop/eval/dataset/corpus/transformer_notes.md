# Attention Is All You Need (Paper Notes)

## 1 Architecture Overview
The Transformer replaces recurrence entirely with multi-head self-attention, enabling parallel sequence training.

## 2 Scaled Dot-Product Attention
Given queries Q, keys K, and values V, attention weights are computed by taking dot products of Q and K, scaling by `1 / sqrt(d_k)` to prevent softmax saturation, and applying softmax.
Time complexity for sequence length n and dimension d is `O(n^2 * d)`.

## 3 Multi-Head Attention
Instead of a single attention function, Multi-Head Attention projects Q, K, V into h=8 subspaces with d_k = d_v = 64 (for d_model = 512).
