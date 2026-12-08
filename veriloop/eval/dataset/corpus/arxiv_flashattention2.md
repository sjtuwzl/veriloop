# FlashAttention-2 (arXiv:2307.08691)

FlashAttention-2:Faster Attention with Better Parallelism and Work Partitioning

Skip to main content

Title:

Content selection saved. Describe the issue below:

Description:

License: arXiv.org perpetual non-exclusive license

arXiv:2307.08691v1 [cs.LG] 17 Jul 2023

# FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning

Tri Dao

Affiliation: trid@cs.stanford.edu

Affiliation: Department of Computer Science, Princeton University

Affiliation: Department of Computer Science, Stanford University

Abstract

Scaling Transformers to longer sequence lengths has been a major problem in the
last several years, promising to improve performance in language modeling and
high-resolution image understanding, as well as to unlock new applications in
code, audio, and video generation.
The attention layer is the main bottleneck in scaling to longer sequences, as
its runtime and memory increase quadratically in the sequence length.
FlashAttention [5] exploits the asymmetric GPU memory
hierarchy to bring significant memory saving (linear instead of quadratic) and
runtime speedup (2-4×\times compared to optimized baselines), with no approximation.
However, FlashAttention is still not nearly as fast as optimized matrix-multiply
(GEMM) operations, reaching only 25-40% of the theoretical maximum FLOPs/s.
We observe that the inefficiency is due to suboptimal work partitioning between
different thread blocks and warps on the GPU, causing either low-occupancy or
unnecessary shared memory reads/writes.
We propose FlashAttention-2, with better work partitioning to address these issues.
In particular, we (1) tweak the algorithm to reduce the number of non-matmul
FLOPs (2) parallelize the attention computation, even for a single head, across
different thread blocks to increase occupancy, and (3) within each thread block,
distribute the work between warps to reduce communication through shared memory.
These yield around 2×\times speedup compared to FlashAttention, reaching 50-73% of the
theoretical maximum FLOPs/s on A100 and getting close to the efficiency of GEMM
operations.
We empirically validate that when used end-to-end to train GPT-style models,
FlashAttention-2 reaches training speed of up to 225 TFLOPs/s per A100 GPU (72% model
FLOPs utilization).11
1

FlashAttention-2 is available at https://github.com/Dao-AILab/flash-attention

## 1 Introduction

Scaling up the context length of Transformers [18] is a
challenge, since the attention layer at their heart has runtime and
memory requirements quadratic in the input sequence length.
Ideally, we would like to go beyond the standard 2k sequence length limit to
train models to understand books, high resolution images, and long-form videos.
Just within the last year, there have been several language models with much
longer context than before: GPT-4 [12] with context
length 32k, MosaicML’s MPT with context length 65k, and Anthropic’s
Claude with context length 100k.
Emerging use cases such as long document querying and story writing have
demonstrated a need for models with such long context.

To reduce the computational requirement of attention on such long context, there
have been numerous methods proposed to approximate
attention [9, 14, 19, 8, 4, 2, 20, 3].
Though these methods have seen some use cases, as far as we know, most
large-scale training runs still use standard attention.
Motivated by this, Dao et al. [5] proposed to reorder the
attention computation and leverages classical techniques (tiling, recomputation)
to significantly speed it up and reduce memory usage from quadratic to linear in
sequence length.
This yields 2-4×\times wall-clock time speedup over optimized baselines, up to
10-20×\times memory saving, with no approximation, and as a result FlashAttention has
seen wide adoption in large-scale training and inference of Transformers.

However, context length increases even more, FlashAttention is still not nearly as
efficient as other primitives such as matrix-multiply (GEMM).
In particular, while FlashAttention is already 2-4×\times faster than a standard
attention implementation, the forward pass only reaches 30-50% of the
theoretical maximum FLOPs/s of the device (Fig. 5), while
the backward pass is even more challenging, reaching only 25-35% of maximum
throughput on A100 GPU (Fig. 6).
In contrast, optimized GEMM can reach up to 80-90% of the theoretical maximum
device throughput.
Through careful profiling, we observe that FlashAttention still has suboptimal work
partitioning between different thread blocks and warps on the GPU, causing
either low-occupancy or unnecessary shared memory reads/writes.

Building on FlashAttention, we propose FlashAttention-2 with better parallelism and work
partitioning to address these challenges.

- 1.

In Section 3.1, we tweak the algorithms to reduce the number of non-matmul FLOPs while not
changing the output.
While the non-matmul FLOPs only account for a small fraction of the total FLOPs,
they take longer to perform as GPUs have specialized units for matrix multiply,
and as a result the matmul throughput can be up to 16×\times higher than non-matmul
throughput.
It is thus important to reduce non-matmul FLOPs and spend as much time as
possible doing matmul FLOPs.

- 2.

We propose to parallelize both the forward pass and backward pass along
the sequence length dimension, in addition to the batch and number of heads
dimension. This increases occupancy (utilization of GPU resources) in the case
where the sequences are long (and hence batch size is often small).

- 3.

Even within one block of attention computation, we partition the work
between different warps of a thread block to reduce communication and shared
memory reads/writes.

In Section 4, we empirically validate that FlashAttention-2 yields significant speedup compared to
even FlashAttention. Benchmarks on different settings (with or without causal mask,
different head dimensions) show that FlashAttention-2 achieves around 2×\times speedup over
FlashAttention, reaching up to 73% of the theoretical max throughput in the
forward pass, and up to 63% of the theoretical max throughput in the backward pass.
When used end-to-end to train GPT-style models, we reach training speed of up to
225 TFLOPs/s per A100 GPU.

## 2 Background

We provide some background on the performance characteristics and execution
model of GPUs.
We also describe the standard implementation of attention, as well as
FlashAttention.

### 2.1 Hardware characteristics

GPU performance characteristics.
The GPU consists of compute elements (e.g., floating point arithmetic units) and
a memory hierarchy.
Most modern GPUs contain specialized units to accelerate matrix multiply in
low-precision (e.g., Tensor Cores on Nvidia GPUs for FP16/BF16 matrix multiply).
The memory hierarchy comprise of high bandwidth memory (HBM), and on-chip SRAM
(aka shared memory).
As an example, the A100 GPU has 40-80GB of high bandwidth memory (HBM) with
bandwidth 1.5-2.0TB/s and 192KB of on-chip SRAM per each of 108 streaming
multiprocessors with bandwidth estimated around 19TB/s [7, 6].
As the L2 cache is not directly controllable by the programmer, we focus on the
HBM and SRAM for the purpose of this discussion.

Execution Model.
GPUs have a massive number of threads to execute an operation
(called a kernel).
Threads are organized into thread blocks, which are scheduled to run on
streaming multiprocessors (SMs).
Within each thread blocks, threads are grouped into warps (a group of 32
threads).
Threads within a warp can communicate by fast shuffle instructions or cooperate
to perform matrix multiply.
Warps within a thread block can communicate by reading from / writing to shared memory.
Each kernel loads inputs from HBM to registers and SRAM, computes, then writes outputs to HBM.

### 2.2 Standard Attention Implementation

Given input sequences 𝐐,𝐊,𝐕∈ℝN×d\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{N\times d} where NN is the sequence length and
dd is the head dimension, we want to compute the attention output 𝐎∈ℝN×d\mathbf{O}\in\mathbb{R}^{N\times d}:

𝐒=𝐐𝐊⊤∈ℝN×N,𝐏=softmax⁡(𝐒)∈ℝN×N,𝐎=𝐏𝐕∈ℝN×d,\mathbf{S}=\mathbf{Q}\mathbf{K}^{\top}\in\mathbb{R}^{N\times N},\quad\mathbf{P}=\mathrm{softmax}(\mathbf{S})\in\mathbb{R}^{N\times N},\quad\mathbf{O}=\mathbf{P}\mathbf{V}\in\mathbb{R}^{N\times d},

where softmax\mathrm{softmax} is applied row-wise.22
2

For clarity of exposition, we
omit the scaling of 𝐐𝐊⊤\mathbf{Q}\mathbf{K}^{\top} (typically by 1/d1/\mathrm{d}), and optionally
elementwise masking on 𝐒\mathbf{S} and/or dropout applied to 𝐏\mathbf{P} For multi-head
attention (MHA), this same computation is performed in parallel across many
heads, and parallel over the batch dimension (number of input sequences in a
batch).

The backward pass of attention proceeds as follows.
Let 𝐝𝐎∈ℝN×d\mathbf{dO}\in\mathbb{R}^{N\times d} be the gradient of 𝐎\mathbf{O} with respect to some loss
function. Then by the chain rule (aka backpropagation):

𝐝𝐕\displaystyle\mathbf{dV}
=𝐏⊤​𝐝𝐎∈ℝN×d\displaystyle=\mathbf{P}^{\top}\mathbf{dO}\in\mathbb{R}^{N\times d}

𝐝𝐏\displaystyle\mathbf{dP}
=𝐝𝐎𝐕⊤∈ℝN×N\displaystyle=\mathbf{dO}\mathbf{V}^{\top}\in\mathbb{R}^{N\times N}

𝐝𝐒\displaystyle\mathbf{dS}
=dsoftmax⁡(𝐝𝐏)∈ℝN×N\displaystyle=\mathrm{dsoftmax}(\mathbf{dP})\in\mathbb{R}^{N\times N}

𝐝𝐐\displaystyle\mathbf{dQ}
=𝐝𝐒𝐊∈ℝN×d\displaystyle=\mathbf{dS}\mathbf{K}\in\mathbb{R}^{N\times d}

𝐝𝐊\displaystyle\mathbf{dK}
=𝐐𝐝𝐒⊤∈ℝN×d,\displaystyle=\mathbf{Q}\mathbf{dS}^{\top}\in\mathbb{R}^{N\times d},

where dsoftmax\mathrm{dsoftmax} is the gradient (backward pass) of softmax applied row-wise.
One can work out that if p=softmax⁡(s)p=\mathrm{softmax}(s) for some vector ss and pp, then
with output gradient d​pdp, the input gradient d​s=(diag⁡(p)−p​p⊤)​d​pds=(\mathrm{diag}(p)-pp^{\top})dp.

Standard attention implementations materialize the matrices 𝐒\mathbf{S} and 𝐏\mathbf{P} to
HBM, which takes O⁡(N2)O(N^{2}) memory.
Often N≫dN\gg d (typically NN is on the order of 1k–8k and dd is around 64–128).
The standard attention implementation (1) calls the matrix multiply (GEMM)
subroutine to multiply 𝐒=𝐐𝐊⊤\mathbf{S}=\mathbf{Q}\mathbf{K}^{\top}, writes the result to HBM, then (2)
loads §\lx@sectionsign from HBM to compute softmax and write the result 𝐏\mathbf{P} to HBM, and
finally (3) calls GEMM to get 𝐎=𝐏𝐕\mathbf{O}=\mathbf{P}\mathbf{V}.
As most of the operations are bounded by memory bandwidth, the large number of
memory accesses translates to slow wall-clock time.
Moreover, the required memory is O⁡(N2)O(N^{2}) due to having to materialize 𝐒\mathbf{S} and
𝐏\mathbf{P}.
Moreover, one has to save 𝐏∈ℝN×N\mathbf{P}\in\mathbb{R}^{N\times N} for the backward pass to compute the
gradients.

### 2.3 FlashAttention

To speed up attention on hardware accelerators such as GPU,
[5] proposes an algorithm to reduce the memory
reads/writes while maintaining the same output (without approximation).

#### 2.3.1 Forward pass

FlashAttention applies the classical technique of tiling to reduce memory IOs, by
(1) loading blocks of inputs from HBM to SRAM, (2) computing attention with
respect to that block, and then (3) updating the output without writing the
large intermediate matrices 𝐒\mathbf{S} and 𝐏\mathbf{P} to HBM.
As the softmax couples entire rows or blocks of row, online
softmax [11, 13] can split the attention
computation into blocks, and rescale the output of each block to finally get the
right result (with no approximation).
By significantly reducing the amount of memory reads/writes, FlashAttention yields
2-4×\times wall-clock speedup over optimized baseline attention implementations.

We describe the online softmax technique [11] and how it is
used in attention [13].
For simplicity, consider just one row block of the attention matrix 𝐒\mathbf{S}, of the form
[𝐒(1)𝐒(2)]\begin{bmatrix}\mathbf{S}^{(1)}&\mathbf{S}^{(2)}\end{bmatrix} for some matrices
𝐒(1),𝐒(2)∈ℝBr×Bc\mathbf{S}^{(1)},\mathbf{S}^{(2)}\in\mathbb{R}^{B_{r}\times B_{c}}, where BrB_{r} and BcB_{c} are the row and
column block sizes.
We want to compute softmax of this row block and multiply with the value,
of the form [𝐕(1)𝐕(2)]\begin{bmatrix}\mathbf{V}^{(1)}\\
\mathbf{V}^{(2)}\end{bmatrix} for some
matrices 𝐕(1),𝐕(2)∈ℝBc×d\mathbf{V}^{(1)},\mathbf{V}^{(2)}\in\mathbb{R}^{B_{c}\times d}.
Standard softmax would compute:

m\displaystyle m
=max⁡(rowmax⁡(𝐒(1)),rowmax⁡(𝐒(2)))∈ℝBr\displaystyle=\max(\mathrm{rowmax}(\mathbf{S}^{(1)}),\mathrm{rowmax}(\mathbf{S}^{(2)}))\in\mathbb{R}^{B_{r}}

ℓ\displaystyle\ell
=rowsum⁡(e𝐒(1)−m)+rowsum⁡(e𝐒(2)−m)∈ℝBr\displaystyle=\mathrm{rowsum}(e^{\mathbf{S}^{(1)}-m})+\mathrm{rowsum}(e^{\mathbf{S}^{(2)}-m})\in\mathbb{R}^{B_{r}}

𝐏\displaystyle\mathbf{P}
=[𝐏(1)𝐏(2)]=diag​(ℓ)−1​[e𝐒(1)−me𝐒(2)−m]∈ℝBr×2​Bc\displaystyle=\begin{bmatrix}\mathbf{P}^{(1)}&\mathbf{P}^{(2)}\end{bmatrix}=\mathrm{diag}(\ell)^{-1}\begin{bmatrix}e^{\mathbf{S}^{(1)}-m}&e^{\mathbf{S}^{(2)}-m}\end{bmatrix}\in\mathbb{R}^{B_{r}\times 2B_{c}}

𝐎\displaystyle\mathbf{O}
=[𝐏(1)𝐏(2)]​[𝐕(1)𝐕(2)]=diag​(ℓ)−1​e𝐒(1)−m​𝐕(1)+e𝐒(2)−m​𝐕(2)∈ℝBr×d.\displaystyle=\begin{bmatrix}\mathbf{P}^{(1)}&\mathbf{P}^{(2)}\end{bmatrix}\begin{bmatrix}\mathbf{V}^{(1)}\\
\mathbf{V}^{(2)}\end{bmatrix}=\mathrm{diag}(\ell)^{-1}e^{\mathbf{S}^{(1)}-m}\mathbf{V}^{(1)}+e^{\mathbf{S}^{(2)}-m}\mathbf{V}^{(2)}\in\mathbb{R}^{B_{r}\times d}.

Online softmax instead computes “local” softmax with respect to each block and
rescale to get the right output at the end:

m(1)\displaystyle m^{(1)}
=rowmax⁡(𝐒(1))∈ℝBr\displaystyle=\mathrm{rowmax}(\mathbf{S}^{(1)})\in\mathbb{R}^{B_{r}}

ℓ(1)\displaystyle\ell^{(1)}
=rowsum⁡(e𝐒(1)−m(1))∈ℝBr\displaystyle=\mathrm{rowsum}(e^{\mathbf{S}^{(1)}-m^{(1)}})\in\mathbb{R}^{B_{r}}

𝐏~(1)\displaystyle\tilde{\mathbf{P}}^{(1)}
=diag​(ℓ(1))−1​e𝐒(1)−m(1)∈ℝBr×Bc\displaystyle=\mathrm{diag}(\ell^{(1)})^{-1}e^{\mathbf{S}^{(1)}-m^{(1)}}\in\mathbb{R}^{B_{r}\times B_{c}}

𝐎(1)\displaystyle\mathbf{O}^{(1)}
=𝐏~(1)​𝐕(1)=diag​(ℓ(1))−1​e𝐒(1)−m(1)​𝐕(1)∈ℝBr×d\displaystyle=\tilde{\mathbf{P}}^{(1)}\mathbf{V}^{(1)}=\mathrm{diag}(\ell^{(1)})^{-1}e^{\mathbf{S}^{(1)}-m^{(1)}}\mathbf{V}^{(1)}\in\mathbb{R}^{B_{r}\times d}

m(2)\displaystyle m^{(2)}
=max⁡(m(1),rowmax⁡(𝐒(2)))=m\displaystyle=\max(m^{(1)},\mathrm{rowmax}(\mathbf{S}^{(2)}))=m

ℓ(2)\displaystyle\ell^{(2)}
=em(1)−m(2)​ℓ(1)+rowsum⁡(e𝐒(2)−m(2))=rowsum⁡(e𝐒(1)−m)+rowsum⁡(e𝐒(2)−m)=ℓ\displaystyle=e^{m^{(1)}-m^{(2)}}\ell^{(1)}+\mathrm{rowsum}(e^{\mathbf{S}^{(2)}-m^{(2)}})=\mathrm{rowsum}(e^{\mathbf{S}^{(1)}-m})+\mathrm{rowsum}(e^{\mathbf{S}^{(2)}-m})=\ell

𝐏~(2)\displaystyle\tilde{\mathbf{P}}^{(2)}
=diag​(ℓ(2))−1​e𝐒(2)−m(2)\displaystyle=\mathrm{diag}(\ell^{(2)})^{-1}e^{\mathbf{S}^{(2)}-m^{(2)}}

𝐎(2)\displaystyle\mathbf{O}^{(2)}
=diag​(ℓ(1)/ℓ(2))−1​𝐎(1)+𝐏~(2)​𝐕(2)=diag​(ℓ(2))−1​es(1)−m​𝐕(1)+diag​(ℓ(2))−1​es(2)−m​𝐕(2)=𝐎.\displaystyle=\mathrm{diag}(\ell^{(1)}/\ell^{(2)})^{-1}\mathbf{O}^{(1)}+\tilde{\mathbf{P}}^{(2)}\mathbf{V}^{(2)}=\mathrm{diag}(\ell^{(2)})^{-1}e^{s^{(1)}-m}\mathbf{V}^{(1)}+\mathrm{diag}(\ell^{(2)})^{-1}e^{s^{(2)}-m}\mathbf{V}^{(2)}=\mathbf{O}.

We show how FlashAttention uses online softmax to enable tiling
(Fig. 1) to reduce memory reads/writes.

Figure 1: Diagram of how FlashAttention forward
pass is performed, when the key 𝐊\mathbf{K} is partitioned into two blocks and the
value 𝐕\mathbf{V} is also partitioned into two blocks.
By computing attention with respect to each block and rescaling the output,
we get the right answer at the end, while avoiding expensive memory
reads/writes of the intermediate matrices 𝐒\mathbf{S} and 𝐏\mathbf{P}.
We simplify the diagram, omitting the step in softmax that subtracts each
element by the row-wise max.

#### 2.3.2 Backward pass

In the backward pass, by re-computing the values of the attention matrices 𝐒\mathbf{S}
and 𝐏\mathbf{P} once blocks of inputs 𝐐,𝐊,𝐕\mathbf{Q},\mathbf{K},\mathbf{V} are already loaded to SRAM,
FlashAttention avoids having to store large intermediate values.
By not having to save the large matrices 𝐒\mathbf{S} and 𝐏\mathbf{P} of size N×NN\times N,
FlashAttention yields 10-20×\times memory saving depending on sequence length (memory
required in linear in sequence length NN instead of quadratic).
The backward pass also achieves 2-4×\times wall-clock speedup due to reduce memory
reads/writes.

The backward pass applies tiling to the equations in Section 2.2.
Though the backward pass is simpler than the forward pass conceptually (there is
no softmax rescaling), the implementation is significantly more involved.
This is because there are more values to be kept in SRAM to perform 5 matrix
multiples in the backward pass, compared to just 2 matrix multiples in the
forward pass.

## 3 FlashAttention-2: Algorithm, Parallelism, and Work Partitioning

We describe the FlashAttention-2 algorithm, which includes several tweaks to FlashAttention to reduce the number of non-matmul FLOPs.
We then describe how to parallelize the computation on different thread blocks
to make full use the GPU resources.
Finally we describe we partition the work between different warps within one
thread block to reduce the amount of shared memory access.
These improvements lead to 2-3×\times speedup as validated in Section 4.

### 3.1 Algorithm

We tweak the algorithm from FlashAttention to reduce the number of non-matmul
FLOPs.
This is because modern GPUs have specialized compute units (e.g., Tensor Cores
on Nvidia GPUs) that makes matmul much faster.
As an example, the A100 GPU has a max theoretical throughput of 312 TFLOPs/s of
FP16/BF16 matmul, but only 19.5 TFLOPs/s of non-matmul FP32.
Another way to think about this is that each non-matmul FLOP is 16×\times more
expensive than a matmul FLOP.
To maintain high throughput (e.g., more than 50% of the maximum theoretical
TFLOPs/s), we want to spend as much time on matmul FLOPs as possible.

#### 3.1.1 Forward pass

We revisit the online softmax trick as shown in Section 2.3 and make
two minor tweaks to reduce non-matmul FLOPs:

- 1.

We do not have to rescale both terms of the output update by diag​(ℓ(2))−1\mathrm{diag}(\ell^{(2)})^{-1}:

𝐎(2)=diag​(ℓ(1)/ℓ(2))−1​𝐎(1)+diag​(ℓ(2))−1​e𝐒(2)−m(2)​𝐕(2).\mathbf{O}^{(2)}=\mathrm{diag}(\ell^{(1)}/\ell^{(2)})^{-1}\mathbf{O}^{(1)}+\mathrm{diag}(\ell^{(2)})^{-1}e^{\mathbf{S}^{(2)}-m^{(2)}}\mathbf{V}^{(2)}.

We can instead maintain an “un-scaled” version of 𝐎(2)\mathbf{O}^{(2)} and keep
around the statistics ℓ(2)\ell^{(2)}:

𝐎~(2)=diag​(ℓ(1))−1​𝐎(1)+e𝐒(2)−m(2)​𝐕(2).\tilde{\mathbf{O}}^{(2)}=\mathrm{diag}(\ell^{(1)})^{-1}\mathbf{O}^{(1)}+e^{\mathbf{S}^{(2)}-m^{(2)}}\mathbf{V}^{(2)}.

Only at the every end of the loop do we scale the final
𝐎~(last)\tilde{\mathbf{O}}^{(\mathrm{last})} by diag​(ℓ(last))−1\mathrm{diag}(\ell^{(\mathrm{last})})^{-1} to get
the right output.

- 2.

We do not have to save both the max m(j)m^{(j)} and the sum of
exponentials ℓ(j)\ell^{(j)} for the backward pass. We only need to store the
logsumexp L(j)=m(j)+log⁡(ℓ(j))L^{(j)}=m^{(j)}+\log(\ell^{(j)}).

In the simple case of 2 blocks in Section 2.3, the online softmax
trick now becomes:

m(1)\displaystyle m^{(1)}
=rowmax⁡(𝐒(1))∈ℝBr\displaystyle=\mathrm{rowmax}(\mathbf{S}^{(1)})\in\mathbb{R}^{B_{r}}

ℓ(1)\displaystyle\ell^{(1)}
=rowsum⁡(e𝐒(1)−m(1))∈ℝBr\displaystyle=\mathrm{rowsum}(e^{\mathbf{S}^{(1)}-m^{(1)}})\in\mathbb{R}^{B_{r}}

𝐎(1)~\displaystyle\tilde{\mathbf{O}^{(1)}}
=e𝐒(1)−m(1)​𝐕(1)∈ℝBr×d\displaystyle=e^{\mathbf{S}^{(1)}-m^{(1)}}\mathbf{V}^{(1)}\in\mathbb{R}^{B_{r}\times d}

m(2)\displaystyle m^{(2)}
=max⁡(m(1),rowmax⁡(𝐒(2)))=m\displaystyle=\max(m^{(1)},\mathrm{rowmax}(\mathbf{S}^{(2)}))=m

ℓ(2)\displaystyle\ell^{(2)}
=em(1)−m(2)​ℓ(1)+rowsum⁡(e𝐒(2)−m(2))=rowsum⁡(e𝐒(1)−m)+rowsum⁡(e𝐒(2)−m)=ℓ\displaystyle=e^{m^{(1)}-m^{(2)}}\ell^{(1)}+\mathrm{rowsum}(e^{\mathbf{S}^{(2)}-m^{(2)}})=\mathrm{rowsum}(e^{\mathbf{S}^{(1)}-m})+\mathrm{rowsum}(e^{\mathbf{S}^{(2)}-m})=\ell

𝐏~(2)\displaystyle\tilde{\mathbf{P}}^{(2)}
=diag​(ℓ(2))−1​e𝐒(2)−m(2)\displaystyle=\mathrm{diag}(\ell^{(2)})^{-1}e^{\mathbf{S}^{(2)}-m^{(2)}}

𝐎~(2)\displaystyle\tilde{\mathbf{O}}^{(2)}
=diag​(em(1)−m(2))−1​𝐎~(1)+e𝐒(2)−m(2)​𝐕(2)=es(1)−m​𝐕(1)+es(2)−m​𝐕(2)\displaystyle=\mathrm{diag}(e^{m^{(1)}-m^{(2)}})^{-1}\tilde{\mathbf{O}}^{(1)}+e^{\mathbf{S}^{(2)}-m^{(2)}}\mathbf{V}^{(2)}=e^{s^{(1)}-m}\mathbf{V}^{(1)}+e^{s^{(2)}-m}\mathbf{V}^{(2)}

𝐎(2)\displaystyle\mathbf{O}^{(2)}
=diag​(ℓ(2))−1​𝐎~(2)=𝐎.\displaystyle=\mathrm{diag}(\ell^{(2)})^{-1}\tilde{\mathbf{O}}^{(2)}=\mathbf{O}.

We describe the full FlashAttention-2 forward pass in Algorithm 1.

Algorithm 1 FlashAttention-2 forward pass

0:

Matrices 𝐐,𝐊,𝐕∈ℝN×d\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{N\times d} in HBM, block sizes BcB_{c}, BrB_{r}.

1:

Divide 𝐐\mathbf{Q} into Tr=⌈NBr⌉T_{r}=\left\lceil\frac{N}{B_{r}}\right\rceil blocks 𝐐1,…,𝐐Tr\mathbf{Q}_{1},\dots,\mathbf{Q}_{T_{r}} of size Br×dB_{r}\times d each,
and divide 𝐊,𝐕\mathbf{K},\mathbf{V} in to Tc=⌈NBc⌉T_{c}=\left\lceil\frac{N}{B_{c}}\right\rceil blocks 𝐊1,…,𝐊Tc\mathbf{K}_{1},\dots,\mathbf{K}_{T_{c}} and
𝐕1,…,𝐕Tc\mathbf{V}_{1},\dots,\mathbf{V}_{T_{c}}, of size Bc×dB_{c}\times d each.

2:

Divide the output 𝐎∈ℝN×d\mathbf{O}\in\mathbb{R}^{N\times d} into TrT_{r} blocks 𝐎i,…,𝐎Tr\mathbf{O}_{i},\dots,\mathbf{O}_{T_{r}} of size
Br×dB_{r}\times d each, and divide the logsumexp LL into TrT_{r} blocks Li,…,LTrL_{i},\dots,L_{T_{r}} of size
BrB_{r} each.

3:

for 1≤i≤Tr1\leq i\leq T_{r} do

4:

Load 𝐐i\mathbf{Q}_{i} from HBM to on-chip SRAM.

5:

On chip, initialize 𝐎i(0)=(0)Br×d∈ℝBr×d,ℓi(0)=(0)Br∈ℝBr,mi(0)=(−∞)Br∈ℝBr\mathbf{O}_{i}^{(0)}=(0)_{B_{r}\times d}\in\mathbb{R}^{B_{r}\times d},\ell_{i}^{(0)}=(0)_{B_{r}}\in\mathbb{R}^{B_{r}},m_{i}^{(0)}=(-\infty)_{B_{r}}\in\mathbb{R}^{B_{r}}.

6:

for 1≤j≤Tc1\leq j\leq T_{c} do

7:

Load 𝐊j,𝐕j\mathbf{K}_{j},\mathbf{V}_{j} from HBM to on-chip SRAM.

8:

On chip, compute 𝐒i(j)=𝐐i​𝐊jT∈ℝBr×Bc\mathbf{S}_{i}^{(j)}=\mathbf{Q}_{i}\mathbf{K}_{j}^{T}\in\mathbb{R}^{B_{r}\times B_{c}}.

9:

On chip, compute
mi(j)=max⁡(mi(j−1),rowmax⁡(𝐒i(j)))∈ℝBrm_{i}^{(j)}=\mathrm{max}(m_{i}^{(j-1)},\mathrm{rowmax}(\mathbf{S}_{i}^{(j)}))\in\mathbb{R}^{B_{r}}, 𝐏~i(j)=exp⁡(𝐒i(j)−mi(j))∈ℝBr×Bc\tilde{\mathbf{P}}_{i}^{(j)}=\exp(\mathbf{S}_{i}^{(j)}-m_{i}^{(j)})\in\mathbb{R}^{B_{r}\times B_{c}} (pointwise),
ℓi(j)=emij−1−mi(j)​ℓi(j−1)+rowsum⁡(𝐏~i(j))∈ℝBr\ell_{i}^{(j)}=e^{m_{i}^{j-1}-m_{i}^{(j)}}\ell_{i}^{(j-1)}+\mathrm{rowsum}(\tilde{\mathbf{P}}_{i}^{(j)})\in\mathbb{R}^{B_{r}}.

10:

On chip, compute
𝐎i(j)=diag​(emi(j−1)−mi(j))−1​𝐎i(j−1)+𝐏~i(j)​𝐕j\mathbf{O}_{i}^{(j)}=\mathrm{diag}(e^{m_{i}^{(j-1)}-m_{i}^{(j)}})^{-1}\mathbf{O}_{i}^{(j-1)}+\tilde{\mathbf{P}}_{i}^{(j)}\mathbf{V}_{j}.

11:

end for

12:

On chip, compute 𝐎i=diag​(ℓi(Tc))−1​𝐎i(Tc)\mathbf{O}_{i}=\mathrm{diag}(\ell_{i}^{(T_{c})})^{-1}\mathbf{O}_{i}^{(T_{c})}.

13:

On chip, compute Li=mi(Tc)+log⁡(ℓi(Tc))L_{i}=m_{i}^{(T_{c})}+\log(\ell_{i}^{(T_{c})}).

14:

Write 𝐎i\mathbf{O}_{i} to HBM as the ii-th block of 𝐎\mathbf{O}.

15:

Write LiL_{i} to HBM as the ii-th block of LL.

16:

end for

17:

Return the output 𝐎\mathbf{O} and the logsumexp LL.

Causal masking.

One common use case of attention is in auto-regressive language modeling, where
we need to apply a causal mask to the attention matrix 𝐒\mathbf{S} (i.e., any entry
𝐒i​j\mathbf{S}_{ij} with j>ij>i is set to −∞-\infty).

- 1.

As FlashAttention and FlashAttention-2 already operate by blocks, for any blocks
where all the column indices are more than the row indices (approximately half
of the blocks for large sequence length), we can skip the computation of that
block.
This leads to around 1.7-1.8×\times speedup compared to attention without the
causal mask.

- 2.

We do not need to apply the causal mask for blocks whose row indices are
guaranteed to be strictly less than the column indices. This means that for
each row, we only need apply causal mask to 1 block (assuming square block).

Correctness, runtime, and memory requirement.

As with FlashAttention, Algorithm 1 returns the correct output
𝐎=softmax⁡(𝐐𝐊⊤)​𝐕\mathbf{O}=\mathrm{softmax}(\mathbf{Q}\mathbf{K}^{\top})\mathbf{V} (with no approximation), using O⁡(N2​d)O(N^{2}d) FLOPs and
requires O⁡(N)O(N) additional memory beyond inputs and output (to store the
logsumexp LL).
The proof is almost the same as the proof of
Dao et al. [5, Theorem 1], so we omit it here.

#### 3.1.2 Backward pass

The backward pass of FlashAttention-2 is almost the same as that of FlashAttention. We make
a minor tweak to only use the row-wise logsumexp LL instead of both the
row-wise max and row-wise sum of exponentials in the softmax.
We include the backward pass description in Algorithm 2 for completeness.

Algorithm 2 FlashAttention-2 Backward Pass

0:

Matrices 𝐐,𝐊,𝐕,𝐎,𝐝𝐎∈ℝN×d\mathbf{Q},\mathbf{K},\mathbf{V},\mathbf{O},\mathbf{dO}\in\mathbb{R}^{N\times d} in HBM,
vector L∈ℝNL\in\mathbb{R}^{N} in HBM, block sizes BcB_{c}, BrB_{r}.

1:

Divide 𝐐\mathbf{Q} into Tr=⌈NBr⌉T_{r}=\left\lceil\frac{N}{B_{r}}\right\rceil blocks 𝐐1,…,𝐐Tr\mathbf{Q}_{1},\dots,\mathbf{Q}_{T_{r}} of size Br×dB_{r}\times d each,
and divide 𝐊,𝐕\mathbf{K},\mathbf{V} in to Tc=⌈NBc⌉T_{c}=\left\lceil\frac{N}{B_{c}}\right\rceil blocks 𝐊1,…,𝐊Tc\mathbf{K}_{1},\dots,\mathbf{K}_{T_{c}} and
𝐕1,…,𝐕Tc\mathbf{V}_{1},\dots,\mathbf{V}_{T_{c}}, of size Bc×dB_{c}\times d each.

2:

Divide 𝐎\mathbf{O} into TrT_{r} blocks 𝐎i,…,𝐎Tr\mathbf{O}_{i},\dots,\mathbf{O}_{T_{r}} of size
Br×dB_{r}\times d each, divide 𝐝𝐎\mathbf{dO} into TrT_{r} blocks 𝐝𝐎i,…,𝐝𝐎Tr\mathbf{dO}_{i},\dots,\mathbf{dO}_{T_{r}}
of size Br×dB_{r}\times d each, and divide LL into TrT_{r} blocks Li,…,LTrL_{i},\dots,L_{T_{r}} of size
BrB_{r} each.

3:

Initialize 𝐝𝐐=(0)N×d\mathbf{dQ}=(0)_{N\times d} in HBM and divide it into TrT_{r} blocks 𝐝𝐐1,…,𝐝𝐐Tr\mathbf{dQ}_{1},\dots,\mathbf{dQ}_{T_{r}} of size Br×dB_{r}\times d each.
Divide 𝐝𝐊,𝐝𝐕∈ℝN×d\mathbf{dK},\mathbf{dV}\in\mathbb{R}^{N\times d} in to TcT_{c} blocks 𝐝𝐊1,…,𝐝𝐊Tc\mathbf{dK}_{1},\dots,\mathbf{dK}_{T_{c}} and
𝐝𝐕1,…,𝐝𝐕Tc\mathbf{dV}_{1},\dots,\mathbf{dV}_{T_{c}}, of size Bc×dB_{c}\times d each.

4:

Compute D=rowsum⁡(𝐝𝐎∘𝐎)∈ℝdD=\mathrm{rowsum}(\mathbf{dO}\circ\mathbf{O})\in\mathbb{R}^{d} (pointwise multiply), write
DD to HBM and divide it into TrT_{r} blocks D1,…,DTrD_{1},\dots,D_{T_{r}} of size
BrB_{r} each.

5:

for 1≤j≤Tc1\leq j\leq T_{c} do

6:

Load 𝐊j,𝐕j\mathbf{K}_{j},\mathbf{V}_{j} from HBM to on-chip SRAM.

7:

Initialize 𝐝𝐊j=(0)Bc×d,𝐝𝐕j=(0)Bc×d\mathbf{dK}_{j}=(0)_{B_{c}\times d},\mathbf{dV}_{j}=(0)_{B_{c}\times d} on SRAM.

8:

for 1≤i≤Tr1\leq i\leq T_{r} do

9:

Load 𝐐i,𝐎i,𝐝𝐎i,𝐝𝐐i,Li,Di\mathbf{Q}_{i},\mathbf{O}_{i},\mathbf{dO}_{i},\mathbf{dQ}_{i},L_{i},D_{i} from HBM to on-chip SRAM.

10:

On chip, compute 𝐒i(j)=𝐐i​𝐊jT∈ℝBr×Bc\mathbf{S}_{i}^{(j)}=\mathbf{Q}_{i}\mathbf{K}_{j}^{T}\in\mathbb{R}^{B_{r}\times B_{c}}.

11:

On chip, compute 𝐏i(j)=exp⁡(𝐒i​j−Li)∈ℝBr×Bc\mathbf{P}_{i}^{(j)}=\exp(\mathbf{S}_{ij}-L_{i})\in\mathbb{R}^{B_{r}\times B_{c}}.

12:

On chip, compute
𝐝𝐕j←𝐝𝐕j+(𝐏i(j))⊤​𝐝𝐎i∈ℝBc×d\mathbf{dV}_{j}\leftarrow\mathbf{dV}_{j}+(\mathbf{P}_{i}^{(j)})^{\top}\mathbf{dO}_{i}\in\mathbb{R}^{B_{c}\times d}.

13:

On chip, compute
𝐝𝐏i(j)=𝐝𝐎i​𝐕j⊤∈ℝBr×Bc\mathbf{dP}_{i}^{(j)}=\mathbf{dO}_{i}\mathbf{V}_{j}^{\top}\in\mathbb{R}^{B_{r}\times B_{c}}.

14:

On chip, compute 𝐝𝐒i(j)=𝐏i(j)∘(𝐝𝐏i(j)−Di)∈ℝBr×Bc\mathbf{dS}_{i}^{(j)}=\mathbf{P}_{i}^{(j)}\circ(\mathbf{dP}_{i}^{(j)}-D_{i})\in\mathbb{R}^{B_{r}\times B_{c}}.

15:

Load 𝐝𝐐i\mathbf{dQ}_{i} from HBM to SRAM, then on chip, update
𝐝𝐐i←𝐝𝐐i+𝐝𝐒i(j)​𝐊j∈ℝBr×d\mathbf{dQ}_{i}\leftarrow\mathbf{dQ}_{i}+\mathbf{dS}_{i}^{(j)}\mathbf{K}_{j}\in\mathbb{R}^{B_{r}\times d}, and write
back to HBM.

16:

On chip, compute 𝐝𝐊j←𝐝𝐊j+𝐝𝐒i(j)⊤​𝐐i∈ℝBc×d\mathbf{dK}_{j}\leftarrow\mathbf{dK}_{j}+{\mathbf{dS}_{i}^{(j)}}^{\top}\mathbf{Q}_{i}\in\mathbb{R}^{B_{c}\times d}.

17:

end for

18:

Write 𝐝𝐊j,𝐝𝐕j\mathbf{dK}_{j},\mathbf{dV}_{j} to HBM.

19:

end for

20:

Return 𝐝𝐐,𝐝𝐊,𝐝𝐕\mathbf{dQ},\mathbf{dK},\mathbf{dV}.

Multi-query attention and grouped-query attention.

Multi-query attention (MQA) [15] and grouped-query attention
(GQA) [1] are variants of attention where multiple heads of
query attend to the same head of key and value, in order to reduce the size of
KV cache during inference.
Instead of having to duplicate the key and value heads for the computation, we
implicitly manipulate the indices into the head to perform the same computation.
In the backward pass, we need to sum the gradients 𝐝𝐊\mathbf{dK} and 𝐝𝐕\mathbf{dV} across
different heads that were implicitly duplicated.

### 3.2 Parallelism

The first version of FlashAttention parallelizes over batch size and number of
heads.
We use 1 thread block to process one attention head, and there are overall
batch size⋅number of heads\text{batch size}\cdot\text{number of heads} thread blocks.
Each thread block is scheduled to run on a streaming multiprocessor (SM), and
there are 108 of these SMs on an A100 GPU for example.
This scheduling is efficient when this number is large (say ≥80\geq 80), since we
can effectively use almost all of the compute resources on the GPU.

In the case of long sequences (which usually means small batch sizes or small
number of heads), to make better use of the multiprocessors on the GPU, we now
additionally parallelize over the sequence length dimension.
This results in significant speedup for this regime.

Forward pass.

We see that the outer loop (over sequence length) is embarrassingly parallel,
and we schedule them on different thread blocks that do not need to communicate
with each other.
We also parallelize over the batch dimension and number of heads dimension, as
done in FlashAttention.
The increased parallelism over sequence length helps improve occupancy (fraction
of GPU resources being used) when the batch size and number of heads are small,
leading to speedup in this case.

These ideas of swapping the order of the loop (outer loop over row blocks and
inner loop over column blocks, instead of the other way round in the original
FlashAttention paper), as well as parallelizing over the sequence length dimension
were first suggested and implemented by Phil Tillet in the
Triton [17]
implementation.33
3

https://github.com/openai/triton/blob/main/python/tutorials/06-fused-attention.py

Backward pass.

Notice that the only shared computation between different column blocks is in
update 𝐝𝐐\mathbf{dQ} in Algorithm 2, where we need to load 𝐝𝐐i\mathbf{dQ}_{i} from HBM
to SRAM, then on chip, update
𝐝𝐐i←𝐝𝐐i+𝐝𝐒i(j)​𝐊j\mathbf{dQ}_{i}\leftarrow\mathbf{dQ}_{i}+\mathbf{dS}_{i}^{(j)}\mathbf{K}_{j}, and write back to HBM.
We thus parallelize over the sequence length dimension as well, and schedule 1
thread block for each column block of the backward pass.
We use atomic adds to communicate between different thread blocks to update 𝐝𝐐\mathbf{dQ}.

We describe the parallelization scheme in Fig. 2.

Figure 2: In the forward pass (left), we parallelize the
workers (thread blocks) where each worker takes care of a block of rows of
the attention matrix.
In the backward pass (right), each worker takes care of a block of columns
of the attention matrix.

### 3.3 Work Partitioning Between Warps

As Section 3.2 describe how we schedule thread blocks, even within
each thread block, we also have to decide how to partition the work between
different warps.
We typically use 4 or 8 warps per thread block, and the partitioning is described
in Fig. 3.

Forward pass.

For each block, FlashAttention splits 𝐊\mathbf{K} and 𝐕\mathbf{V} across 4 warps while keeping
𝐐\mathbf{Q} accessible by all warps.
Each warp multiplies to get a slice of 𝐐𝐊⊤\mathbf{Q}\mathbf{K}^{\top}, then they need to multiply
with a slice of 𝐕\mathbf{V} and communicate to add up the result.
This is referred to as the “split-K” scheme.
However, this is inefficient since all warps need to write their intermediate
results out to shared memory, synchronize, then add up the intermediate results.
These shared memory reads/writes slow down the forward pass in FlashAttention.

In FlashAttention-2, we instead split 𝐐\mathbf{Q} across 4 warps while keeping 𝐊\mathbf{K} and 𝐕\mathbf{V}
accessible by all warps.
After each warp performs matrix multiply to get a slice of 𝐐𝐊⊤\mathbf{Q}\mathbf{K}^{\top}, they just need to
multiply with their shared slice of 𝐕\mathbf{V} to get their corresponding
slice of the output.
There is no need for communication between warps.
The reduction in shared memory reads/writes yields speedup (Section 4).

(a) FlashAttention

(b) FlashAttention-2

Figure 3: Work partitioning between different warps in the forward pass

Backward pass.

Similarly for the backward pass, we choose to partition the warps to avoid the
“split-K” scheme.
However, it still requires some synchronization due to the more complicated
dependency between all the different inputs and gradients
𝐐,𝐊,𝐕,𝐎,𝐝𝐎,𝐝𝐐,𝐝𝐊,𝐝𝐕\mathbf{Q},\mathbf{K},\mathbf{V},\mathbf{O},\mathbf{dO},\mathbf{dQ},\mathbf{dK},\mathbf{dV}.
Nevertheless, avoiding “split-K” reduces shared memory reads/writes and again
yields speedup (Section 4).

Tuning block sizes

Increasing block sizes generally reduces shared memory loads/stores, but
increases the number of registers required and the total amount of shared
memory.
Past a certain block size, register spilling causes significant slowdown, or the
amount of shared memory required is larger than what the GPU has available, and
the kernel cannot run at all.
Typically we choose blocks of size {64,128}×{64,128}\{64,128\}\times\{64,128\}, depending on the
head dimension dd and the device shared memory size.

We manually tune for each head dimensions since there are essentially only 4
choices for block sizes, but this could benefit from auto-tuning to avoid this
manual labor.
We leave this to future work.

## 4 Empirical Validation

We evaluate the impact of using FlashAttention-2 to train Transformer models.

- •

Benchmarking attention.
We measure the runtime of FlashAttention-2 across different sequence lengths and
compare it to a standard implementation in PyTorch, FlashAttention, and
FlashAttention in Triton.
We confirm that FlashAttention-2 is 1.7-3.0×\times faster than FlashAttention, 1.3-2.5×\times
faster than FlashAttention in Triton, and 3-10×\times faster than a standard
attention implementation.
FlashAttention-2 reaches up to 230 TFLOPs/s, 73% of the theoretical maximum TFLOPs/s
on A100 GPUs.

- •

End-to-end training speed
When used end-to-end to train GPT-style models of size 1.3B and 2.7B on
sequence lengths either 2k or 8k, FlashAttention-2 yields up to 1.3×\times speedup compared to
FlashAttention and 2.8×\times speedup compared to a baseline without FlashAttention.
FlashAttention-2 reaches up to 225 TFLOPs/s (72% model FLOPs utilization) per A100 GPU.

### 4.1 Benchmarking Attention

We measure the runtime of different attention methods on an A100 80GB SXM4 GPU
for different settings (without / with causal mask, head dimension 64 or 128).
We report the results
in Fig. 4, Fig. 5
and Fig. 6, showing that FlashAttention-2 is around 2×\times faster
than FlashAttention and FlashAttention in xformers (the “cutlass”
implementation).

[Truncated for concise benchmark corpus]

