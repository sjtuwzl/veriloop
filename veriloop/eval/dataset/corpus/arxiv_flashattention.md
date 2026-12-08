# FlashAttention (arXiv:2205.14135)

FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness

Title:

Content selection saved. Describe the issue below:

Description:

arXiv is now an independent nonprofit!
Learn more
×

License: arXiv.org perpetual non-exclusive license

arXiv:2205.14135v2 [cs.LG] 23 Jun 2022

# FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness

Tri Dao

Daniel Y. Fu

Stefano Ermon

Atri Rudra

Christopher Ré

Affiliation: {trid,danfu}@cs.stanford.edu, ermon@stanford.edu, atri@buffalo.edu, chrismre@cs.stanford.edu

Affiliation: Department of Computer Science, Stanford University

Affiliation: Department of Computer Science and Engineering, University at Buffalo, SUNY

Abstract

Transformers are slow and memory-hungry on long sequences, since the time and memory complexity of self-attention are quadratic in sequence length.
Approximate attention methods have attempted to address this problem by
trading off model quality to reduce the compute complexity, but often do not achieve wall-clock speedup.
We argue that a missing principle is making attention algorithms IO-aware—accounting for reads and writes between levels of GPU memory.
We propose FlashAttention, an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes between GPU high bandwidth memory (HBM) and GPU on-chip SRAM.
We analyze the IO complexity of FlashAttention, showing that it requires fewer HBM accesses than standard attention, and is optimal for a range of SRAM sizes.
We also extend FlashAttention to block-sparse attention, yielding an approximate attention algorithm that is faster than any existing approximate attention method.
FlashAttention trains Transformers faster than existing baselines: 15% end-to-end wall-clock speedup on BERT-large (seq. length 512) compared to the MLPerf 1.1 training speed record, 3×\times speedup on GPT-2 (seq. length 1K), and 2.4×\times speedup on long-range arena (seq. length 1K-4K).
FlashAttention and block-sparse FlashAttention enable longer context in Transformers, yielding higher quality models (0.7 better perplexity on GPT-2 and 6.4 points of lift on long-document classification) and entirely new capabilities: the first Transformers to achieve better-than-chance performance on the Path-X challenge (seq. length 16K, 61.4% accuracy) and Path-256 (seq. length 64K, 63.1% accuracy).

## 1 Introduction

Transformer models [82] have emerged as the most widely used architecture in applications such as natural language processing and image classification.
Transformers have grown larger [5] and deeper [83], but equipping them with longer context remains difficult [80], since the self-attention module at their heart has time and memory complexity quadratic in sequence length.
An important question is whether making attention faster and more memory-efficient can help Transformer models address their runtime and memory challenges for long sequences.

Many approximate attention methods have aimed to reduce the compute and memory requirements of attention.
These methods range from sparse-approximation [51, 74] to low-rank approximation [84, 50, 12], and their combinations [3, 92, 9].
Although these methods reduce the compute requirements to linear or near-linear in sequence length, many of them do not display wall-clock speedup against standard attention and have not gained wide adoption. One main reason is that they focus on FLOP reduction (which may not correlate with wall-clock speed) and tend to ignore overheads from memory access (IO).

Figure 1:
Left: FlashAttention uses tiling to prevent materialization of the large N×NN\times N attention matrix (dotted box) on (relatively) slow GPU HBM. In the outer loop (red arrows), FlashAttention loops through blocks of the 𝐊\mathbf{K} and 𝐕\mathbf{V} matrices and loads them to fast on-chip SRAM.
In each block, FlashAttention loops over blocks of 𝐐\mathbf{Q} matrix (blue arrows), loading them to SRAM, and writing the output of the attention computation back to HBM.
Right: Speedup over the PyTorch implementation of attention on GPT-2.
FlashAttention does not read and write the large N×NN\times N attention matrix to HBM, resulting in an 7.6×\times speedup on the attention computation.

In this paper, we argue that a missing principle is making attention algorithms IO-aware [1]—that is, carefully accounting for reads and writes to different levels of fast and slow memory (e.g., between fast GPU on-chip SRAM and relatively slow GPU high bandwidth memory, or HBM [45], Figure 1 left).
On modern GPUs, compute speed has out-paced memory speed [61, 62, 63], and most operations in Transformers are bottlenecked by memory accesses [43].
IO-aware algorithms have been critical for similar memory-bound operations, when reading and writing data can account for a large portion of the runtime—such as database joins [71], image processing [70], numerical linear algebra [4], and more [85, 40].
However, common Python interfaces to deep learning such as PyTorch and Tensorflow do not allow fine-grained control of memory access.

We propose FlashAttention, a new attention algorithm that computes exact attention with far fewer memory accesses.
Our main goal is to avoid reading and writing the attention matrix to and from HBM.
This requires (i) computing the softmax reduction without access to the whole input (ii) not storing the large intermediate attention matrix for the backward pass.
We apply two well-established techniques to address these challenges.
(i) We restructure the attention computation to split the input into blocks and make several passes over input blocks, thus incrementally performing the softmax reduction (also known as tiling). (ii) We store the softmax normalization factor from the forward pass to quickly recompute attention on-chip in the backward pass, which is faster than the standard approach of reading the intermediate attention matrix from HBM.
We implement FlashAttention in CUDA to achieve fine-grained control over memory access and fuse all the attention operations into one GPU kernel.
Even with the increased FLOPs due to recomputation, our algorithm both runs faster (up to 7.6x on GPT-2 [67], Figure 1 right) and uses less memory—linear in sequence length—than standard attention, thanks to the massively reduced amount of HBM access.

We analyze the IO complexity [1] of FlashAttention, proving that it requires O⁡(N2​d2​M−1)O(N^{2}d^{2}M^{-1}) HBM accesses where dd is the head dimension and MM is the size of SRAM, as compared to Ω⁡(N​d+N2)\Omega(Nd+N^{2}) of standard attention.
For typical values of dd and MM, FlashAttention requires many times fewer HBM accesses compared to standard attention (up to 9×\times fewer, as shown in Fig. 2).
Moreover, we provide a lower bound, showing that no exact attention algorithm can asymptotically improve on the number of HBM accesses over all SRAM sizes.

We also show that FlashAttention can serve as a
useful primitive for realizing the potential of approximate attention algorithms by overcoming their issues with memory access overhead.
As a proof of concept, we implement block-sparse FlashAttention, a sparse attention algorithm that is 2-4×\times faster than even FlashAttention, scaling up to sequence length of 64k.
We prove that block-sparse FlashAttention has better IO complexity than FlashAttention by a factor proportional to the sparsity ratio.
We discuss further extensions to other operations (attention on multi-GPU, kernel regression, block-sparse matrix multiply) in Section 5.
We open-source FlashAttention to make it easier to build on this primitive.11
1

FlashAttention code is available at https://github.com/HazyResearch/flash-attention

We empirically validate that FlashAttention speeds up model training and improves model quality by modeling longer context. We also benchmark the runtime and memory footprint of FlashAttention and block-sparse FlashAttention compared to prior attention implementations.

- •

Faster Model Training. FlashAttention trains Transformer models faster in wall-clock time. We train BERT-large (seq. length 512) 15% faster than the training speed record in MLPerf 1.1 [58], GPT2 (seq. length 1K) 3×\times faster than baseline implementations from HuggingFace [87] and Megatron-LM [77], and long-range arena (seq. length 1K-4K) 2.4×\times faster than baselines.

- •

Higher Quality Models. FlashAttention scales Transformers to longer sequences, which improves their quality and enables new capabilities.
We observe a 0.7 improvement in perplexity on GPT-2 and 6.4 points of lift from modeling longer sequences on long-document classification [13].
FlashAttention enables the first Transformer that can achieve better-than-chance performance on the Path-X [80] challenge, solely from using a longer sequence length (16K).
Block-sparse FlashAttention enables a Transformer to scale to even longer sequences (64K), resulting in the first model that can achieve better-than-chance performance on Path-256.

- •

Benchmarking Attention. FlashAttention is up to 3×\times faster than the standard attention implementation across common sequence lengths from 128 to 2K and scales up to 64K.
Up to sequence length of 512, FlashAttention is both faster and more memory-efficient than any existing attention method, whereas for sequence length beyond 1K, some approximate attention methods (e.g., Linformer) start to become faster.
On the other hand, block-sparse FlashAttention is faster than all existing approximate attention methods that we know of.

## 2 Background

We provide some background on the performance characteristics of common deep
learning operations on modern hardware (GPUs).
We also describe the standard implementation of attention.

### 2.1 Hardware Performance

We focus here on GPUs.
Performance on other hardware accelerators are similar [48, 46].

GPU Memory Hierarchy.
The GPU memory hierarchy (Fig. 1 left) comprises multiple forms of memory of different
sizes and speeds, with smaller memory being faster.
As an example, the A100 GPU has 40-80GB of high bandwidth memory (HBM) with
bandwidth 1.5-2.0TB/s and 192KB of on-chip SRAM per each of 108 streaming
multiprocessors with
bandwidth estimated around 19TB/s [45, 44].
The on-chip SRAM is an order of magnitude faster than HBM but many orders of
magnitude smaller in size.
As compute has gotten faster relative to memory speed [61, 62, 63], operations
are increasingly bottlenecked by memory (HBM) accesses.
Thus exploiting fast SRAM becomes more important.

Execution Model.
GPUs have a massive number of threads to execute an operation
(called a kernel).
Each kernel loads inputs from HBM to registers and SRAM, computes, then writes outputs to HBM.

Performance characteristics. Depending on the balance of computation and memory accesses, operations can be
classified as either compute-bound or memory-bound.
This is commonly measured by the arithmetic intensity [85],
which is the number of arithmetic operations per byte of memory access.

- 1.

Compute-bound: the time taken by the operation is determined by how many
arithmetic operations there are, while time accessing HBM
is much smaller. Typical examples are matrix multiply with large inner
dimension, and convolution with large number of channels.

- 2.

Memory-bound: the time taken by the operation is determined by the
number of memory accesses, while time spent in computation is much smaller.
Examples include most other operations:
elementwise (e.g., activation, dropout), and reduction (e.g., sum,
softmax, batch norm, layer norm).

Kernel fusion.
The most common approach to accelerate memory-bound operations is
kernel fusion: if there are multiple operations applied to the same input,
the input can be loaded once from HBM, instead of multiple times for each operation.
Compilers can automatically fuse many elementwise operations [53, 65, 75].
However, in the context of model training, the intermediate values still need
to be written to HBM to save for the backward pass, reducing the
effectiveness of naive kernel fusion.

### 2.2 Standard Attention Implementation

Given input sequences 𝐐,𝐊,𝐕∈ℝN×d\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{N\times d} where NN is the sequence length and
dd is the head dimension, we want to compute the attention output 𝐎∈ℝN×d\mathbf{O}\in\mathbb{R}^{N\times d}:

𝐒=𝐐𝐊⊤∈ℝN×N,𝐏=softmax⁡(𝐒)∈ℝN×N,𝐎=𝐏𝐕∈ℝN×d,\mathbf{S}=\mathbf{Q}\mathbf{K}^{\top}\in\mathbb{R}^{N\times N},\quad\mathbf{P}=\mathrm{softmax}(\mathbf{S})\in\mathbb{R}^{N\times N},\quad\mathbf{O}=\mathbf{P}\mathbf{V}\in\mathbb{R}^{N\times d},

where softmax\mathrm{softmax} is applied row-wise.

Standard attention implementations materialize the matrices 𝐒\mathbf{S} and 𝐏\mathbf{P} to HBM, which takes O⁡(N2)O(N^{2}) memory.
Often N≫dN\gg d (e.g., for GPT2, N=1024N=1024 and d=64d=64).
We describe the standard attention implementation in Algorithm 0.
As some or most of the operations are memory-bound (e.g., softmax), the large number of
memory accesses translates to slow wall-clock time.

This problem is exacerbated by other elementwise operations applied
to the attention matrix, such as masking applied to 𝐒\mathbf{S} or dropout applied to 𝐏\mathbf{P}.
As a result, there have been many attempts to fuse several elementwise
operations, such as fusing masking with softmax [77].

In Section 3.2, we will show that the standard attention implementation
performs HBM accesses quadratic in the sequence length NN.
We also compare the number of FLOPs and number of HBM accesses of standard
attention and of our method (FlashAttention).

Algorithm 0 Standard Attention Implementation

0:

Matrices 𝐐,𝐊,𝐕∈ℝN×d\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{N\times d} in HBM.

1:

Load 𝐐,𝐊\mathbf{Q},\mathbf{K} by blocks from HBM, compute
𝐒=𝐐𝐊⊤\mathbf{S}=\mathbf{Q}\mathbf{K}^{\top}, write 𝐒\mathbf{S} to HBM.

2:

Read 𝐒\mathbf{S} from HBM, compute 𝐏=softmax⁡(𝐒)\mathbf{P}=\mathrm{softmax}(\mathbf{S}), write 𝐏\mathbf{P} to
HBM.

3:

Load 𝐏\mathbf{P} and 𝐕\mathbf{V} by blocks from HBM, compute 𝐎=𝐏𝐕\mathbf{O}=\mathbf{P}\mathbf{V}, write 𝐎\mathbf{O} to
HBM.

4:

Return 𝐎\mathbf{O}.

## 3 FlashAttention: Algorithm, Analysis, and Extensions

We show how to compute exact attention with fewer HBM reads/writes and without storing large intermediate matrices for the backward pass.
This yields an attention algorithm that is both memory efficient and faster
in wall-clock time.
We analyze its IO complexity, showing that our method requires
much fewer HBM accesses compared to standard attention.
We further show that FlashAttention can serve as a useful primitive by extending it to handle block-sparse attention.

We focus here on the forward pass for ease of exposition; Appendix B contains details
for the backward.

### 3.1 An Efficient Attention Algorithm With Tiling and Recomputation

Given the inputs 𝐐,𝐊,𝐕∈ℝN×d\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{N\times d} in HBM, we aim to compute the attention output 𝐎∈ℝN×d\mathbf{O}\in\mathbb{R}^{N\times d} and write it to HBM.
Our goal is to reduce the amount of HBM accesses (to sub-quadratic in NN).

We apply two established techniques (tiling, recomputation) to overcome the
technical challenge of computing exact attention in sub-quadratic HBM accesses.
We describe this in Algorithm 1.
The main idea is that we split the inputs 𝐐,𝐊,𝐕\mathbf{Q},\mathbf{K},\mathbf{V} into blocks,
load them from slow HBM to fast SRAM, then compute the attention output with
respect to those blocks.
By scaling the output of each block by the right normalization factor before
adding them up, we get the correct result at the end.

Tiling.
We compute attention by blocks.
Softmax couples columns of 𝐊\mathbf{K},
so we decompose the large softmax
with scaling [60, 51, 66].

For numerical stability, the softmax of vector x∈ℝBx\in\mathbb{R}^{B} is computed as:

m⁡(x):=maxixi,f⁡(x):=[ex1−m⁡(x)…exB−m⁡(x)],ℓ⁡(x):=∑if​(x)i,softmax⁡(x):=f⁡(x)ℓ⁡(x).m(x):=\max_{i}\ \ x_{i},\quad f(x):=\begin{bmatrix}e^{x_{1}-m(x)}&\ldots&e^{x_{B}-m(x)}\end{bmatrix},\quad\ell(x):=\sum_{i}f(x)_{i},\quad\mathrm{softmax}(x):=\frac{f(x)}{\ell(x)}.

For vectors x(1),x(2)∈ℝBx^{(1)},x^{(2)}\in\mathbb{R}^{B}, we can decompose the softmax of the concatenated x=[x(1)​x(2)]∈ℝ2​Bx=\begin{bmatrix}x^{(1)}\ x^{(2)}\end{bmatrix}\in\mathbb{R}^{2B} as:

m⁡(x)=m⁡([x(1)​x(2)])=max⁡(m⁡(x(1)),m⁡(x(2))),f⁡(x)=[em⁡(x(1))−m⁡(x)​f​(x(1))em⁡(x(2))−m⁡(x)​f​(x(2))],\displaystyle m(x)=m(\begin{bmatrix}x^{(1)}\ x^{(2)}\end{bmatrix})=\max(m(x^{(1)}),m(x^{(2)})),\quad f(x)=\begin{bmatrix}e^{m(x^{(1)})-m(x)}f(x^{(1)})&e^{m(x^{(2)})-m(x)}f(x^{(2)})\end{bmatrix},

ℓ⁡(x)=ℓ⁡([x(1)​x(2)])=em⁡(x(1))−m⁡(x)​ℓ​(x(1))+em⁡(x(2))−m⁡(x)​ℓ​(x(2)),softmax⁡(x)=f⁡(x)ℓ⁡(x).\displaystyle\ell(x)=\ell(\begin{bmatrix}x^{(1)}\ x^{(2)}\end{bmatrix})=e^{m(x^{(1)})-m(x)}\ell(x^{(1)})+e^{m(x^{(2)})-m(x)}\ell(x^{(2)}),\quad\mathrm{softmax}(x)=\frac{f(x)}{\ell(x)}.

Therefore if we keep track of some extra statistics (m⁡(x),ℓ⁡(x)m(x),\ell(x)), we can compute softmax one block at a time.22
2

This style of aggregation is called algebraic aggregation [33].

We thus split the inputs 𝐐,𝐊,𝐕\mathbf{Q},\mathbf{K},\mathbf{V} into blocks (Algorithm 1 line 3), compute the softmax values along with extra statistics (Algorithm 1 line 10), and combine the results (Algorithm 1 line 12).

Recomputation.
One of our goals is to not store O⁡(N2)O(N^{2}) intermediate values for the backward
pass.
The backward pass typically requires the matrices
𝐒,𝐏∈ℝN×N\mathbf{S},\mathbf{P}\in\mathbb{R}^{N\times N} to compute the gradients with respect to 𝐐,𝐊,𝐕\mathbf{Q},\mathbf{K},\mathbf{V}.
However, by storing the output 𝐎\mathbf{O} and the softmax normalization statistics (m,ℓ)(m,\ell), we can
recompute the attention matrix 𝐒\mathbf{S} and 𝐏\mathbf{P} easily in the backward pass from blocks of 𝐐,𝐊,𝐕\mathbf{Q},\mathbf{K},\mathbf{V} in SRAM.
This can be seen as a form of selective gradient checkpointing [34, 10].
While gradient checkpointing has been suggested to reduce the maximum amount of memory required [66], all implementations (that we know off) have to trade speed for memory.
In contrast, even with more FLOPs, our recomputation speeds up the backward pass due to reduced HBM accesses (Fig. 2).
The full backward pass description is in Appendix B.

Implementation details: Kernel fusion.
Tiling enables us to implement our algorithm in one CUDA kernel, loading input from HBM,
performing all the computation steps (matrix multiply, softmax, optionally
masking and dropout, matrix multiply), then write the result back to HBM (masking and dropout in Appendix B).
This avoids repeatedly reading and writing of inputs and outputs from and to HBM.

Algorithm 1 FlashAttention

0:

Matrices 𝐐,𝐊,𝐕∈ℝN×d\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{N\times d} in HBM, on-chip SRAM of
size MM.

1:

Set block sizes Bc=⌈M4​d⌉,Br=min⁡(⌈M4​d⌉,d)B_{c}=\left\lceil\frac{M}{4d}\right\rceil,B_{r}=\min\left(\left\lceil\frac{M}{4d}\right\rceil,d\right).

2:

Initialize 𝐎=(0)N×d∈ℝN×d,ℓ=(0)N∈ℝN,m=(−∞)N∈ℝN\mathbf{O}=(0)_{N\times d}\in\mathbb{R}^{N\times d},\ell=(0)_{N}\in\mathbb{R}^{N},m=(-\infty)_{N}\in\mathbb{R}^{N} in HBM.

3:

Divide 𝐐\mathbf{Q} into Tr=⌈NBr⌉T_{r}=\left\lceil\frac{N}{B_{r}}\right\rceil blocks 𝐐1,…,𝐐Tr\mathbf{Q}_{1},\dots,\mathbf{Q}_{T_{r}} of size Br×dB_{r}\times d each,
and divide 𝐊,𝐕\mathbf{K},\mathbf{V} in to Tc=⌈NBc⌉T_{c}=\left\lceil\frac{N}{B_{c}}\right\rceil blocks 𝐊1,…,𝐊Tc\mathbf{K}_{1},\dots,\mathbf{K}_{T_{c}} and
𝐕1,…,𝐕Tc\mathbf{V}_{1},\dots,\mathbf{V}_{T_{c}}, of size Bc×dB_{c}\times d each.

4:

Divide 𝐎\mathbf{O} into TrT_{r} blocks 𝐎i,…,𝐎Tr\mathbf{O}_{i},\dots,\mathbf{O}_{T_{r}} of size
Br×dB_{r}\times d each, divide ℓ\ell into TrT_{r} blocks ℓi,…,ℓTr\ell_{i},\dots,\ell_{T_{r}} of size
BrB_{r} each, divide mm into TrT_{r} blocks m1,…,mTrm_{1},\dots,m_{T_{r}} of size BrB_{r} each.

5:

for 1≤j≤Tc1\leq j\leq T_{c} do

6:

Load 𝐊j,𝐕j\mathbf{K}_{j},\mathbf{V}_{j} from HBM to on-chip SRAM.

7:

for 1≤i≤Tr1\leq i\leq T_{r} do

8:

Load 𝐐i,𝐎i,ℓi,mi\mathbf{Q}_{i},\mathbf{O}_{i},\ell_{i},m_{i} from HBM to on-chip SRAM.

9:

On chip, compute 𝐒i​j=𝐐i​𝐊jT∈ℝBr×Bc\mathbf{S}_{ij}=\mathbf{Q}_{i}\mathbf{K}_{j}^{T}\in\mathbb{R}^{B_{r}\times B_{c}}.

10:

On chip, compute m~i​j=rowmax⁡(𝐒i​j)∈ℝBr\tilde{m}_{ij}=\mathrm{rowmax}(\mathbf{S}_{ij})\in\mathbb{R}^{B_{r}}, 𝐏~i​j=exp⁡(𝐒i​j−m~i​j)∈ℝBr×Bc\tilde{\mathbf{P}}_{ij}=\exp(\mathbf{S}_{ij}-\tilde{m}_{ij})\in\mathbb{R}^{B_{r}\times B_{c}} (pointwise),
ℓ~i​j=rowsum⁡(𝐏~i​j)∈ℝBr\tilde{\ell}_{ij}=\mathrm{rowsum}(\tilde{\mathbf{P}}_{ij})\in\mathbb{R}^{B_{r}}.

11:

On chip, compute minew=max⁡(mi,m~i​j)∈ℝBrm_{i}^{\mathrm{new}}=\max(m_{i},\tilde{m}_{ij})\in\mathbb{R}^{B_{r}}, ℓinew=emi−minew​ℓi+em~i​j−minew​ℓ~i​j∈ℝBr\ell_{i}^{\mathrm{new}}=e^{m_{i}-m_{i}^{\mathrm{new}}}\ell_{i}+e^{\tilde{m}_{ij}-m_{i}^{\mathrm{new}}}\tilde{\ell}_{ij}\in\mathbb{R}^{B_{r}}.

12:

Write 𝐎i←diag​(ℓinew)−1​(diag⁡(ℓi)​emi−minew​𝐎i+em~i​j−minew​𝐏~i​j​𝐕j)\mathbf{O}_{i}\leftarrow\mathrm{diag}(\ell_{i}^{\mathrm{new}})^{-1}(\mathrm{diag}(\ell_{i})e^{m_{i}-m_{i}^{\mathrm{new}}}\mathbf{O}_{i}+e^{\tilde{m}_{ij}-m_{i}^{\mathrm{new}}}\tilde{\mathbf{P}}_{ij}\mathbf{V}_{j})
to HBM.

13:

Write ℓi←ℓinew\ell_{i}\leftarrow\ell_{i}^{\mathrm{new}}, mi←minewm_{i}\leftarrow m_{i}^{\mathrm{new}} to HBM.

14:

end for

15:

end for

16:

Return 𝐎\mathbf{O}.

We show FlashAttention’s correctness, runtime, and memory requirement (proof in Appendix C).

Theorem 1.

Algorithm 1 returns 𝐎=softmax⁡(𝐐𝐊⊤)​𝐕\mathbf{O}=\mathrm{softmax}(\mathbf{Q}\mathbf{K}^{\top})\mathbf{V} with O⁡(N2​d)O(N^{2}d) FLOPs and
requires O⁡(N)O(N) additional memory beyond inputs and output.

### 3.2 Analysis: IO Complexity of FlashAttention

We analyze the IO complexity of FlashAttention, showing
significant reduction in HBM accesses compared to standard attention.
We also provide a lower bound, proving that no exact attention algorithm can asymptotically improve on HBM accesses over all
SRAM sizes.
Proofs are in Appendix C.

Theorem 2.

Let NN be the sequence length, dd be the head dimension, and MM be size of
SRAM with d≤M≤N​dd\leq M\leq Nd.
Standard attention (Algorithm 0) requires Θ⁡(N​d+N2)\Theta(Nd+N^{2}) HBM
accesses, while FlashAttention (Algorithm 1) requires
Θ⁡(N2​d2​M−1)\Theta(N^{2}d^{2}M^{-1}) HBM accesses.

For typical values of dd (64-128) and MM (around 100KB), d2d^{2} is many
times smaller than MM, and thus FlashAttention requires many times fewer
HBM accesses than standard implementation.
This leads to both faster execution and lower memory footprint, which we
validate in Section 4.3.

The main idea of the proof is that given the SRAM size of MM, we
can load blocks of 𝐊,𝐕\mathbf{K},\mathbf{V} of size Θ⁡(M)\Theta(M) each (Algorithm 1 line 6).
For each block of 𝐊\mathbf{K} and 𝐕\mathbf{V}, we iterate over all blocks of 𝐐\mathbf{Q}
(Algorithm 1 line 8) to compute the
intermediate values, resulting in Θ⁡(N​d​M−1)\Theta(NdM^{-1}) passes over 𝐐\mathbf{Q}.
Each pass loads Θ⁡(N​d)\Theta(Nd) elements, which amounts to Θ⁡(N2​d2​M−1)\Theta(N^{2}d^{2}M^{-1}) HBM accesses.
We similarly prove that the backward pass of standard attention requires
Θ⁡(N​d+N2)\Theta(Nd+N^{2}) HBM accesses while the backward pass of FlashAttention requires
Θ⁡(N2​d2​M−1)\Theta(N^{2}d^{2}M^{-1}) HBM accesses (Appendix B).

We prove a lower-bound: one cannot asymptotically improve on the number of HBM
accesses for all values of MM (the SRAM size) when computing exact attention.

Proposition 3.

Let NN be the sequence length, dd be the head dimension, and MM be size of
SRAM with d≤M≤N​dd\leq M\leq Nd.
There does not exist an algorithm to compute exact attention with
o⁡(N2​d2​M−1)o(N^{2}d^{2}M^{-1}) HBM accesses for all MM in the range
[d,N​d][d,Nd].

The proof relies on the fact that for M=Θ⁡(N​d)M=\Theta(Nd) any algorithm must perform
Ω⁡(N2​d2​M−1)=Ω⁡(N​d)\Omega(N^{2}d^{2}M^{-1})=\Omega(Nd) HBM accesses.
This type of lower bound over a subrange of MM is common in the streaming
algorithms literature [88].
We leave proving parameterized complexity [27] lower
bounds in terms of MM as exciting future work.

We validate that the number of HBM accesses is the main determining factor of
attention run-time.
In Fig. 2 (left), we see that even though FlashAttention has
higher FLOP count compared to standard attention (due to recomputation in the
backward pass), it has much fewer HBM accesses, resulting in much faster
runtime.
In Fig. 2 (middle), we vary the block size BcB_{c} of FlashAttention, which results in different amounts of HBM accesses, and measure the
runtime of the forward pass.
As block size increases, the number of HBM accesses decreases (as we make fewer
passes over the input), and runtime decreases.
For large enough block size (beyond 256), the runtime is then bottlenecked by
other factors (e.g., arithmetic operations).
Moreover, larger block size will not fit into the small SRAM size.

Attention
Standard
FlashAttention

GFLOPs
66.6
75.2

HBM R/W (GB)
40.3
4.4

Runtime (ms)
41.7
7.3

Figure 2:
Left: Forward + backward runtime of
standard attention and FlashAttention for GPT-2 medium
(seq. length 1024, head dim. 64, 16 heads, batch size 64) on
A100 GPU.
HBM access is the primary factor affecting runtime.
Middle: Forward runtime of FlashAttention (seq. length 1024, head
dim. 64, 16 heads, batch size 64)
on A100 GPU. Fewer HBM accesses result in faster runtime, up to a point.
Right: The runtime (for seq. length 4K) of
block-sparse FlashAttention is faster than FlashAttention by a factor proportional
to the sparsity.

### 3.3 Extension: Block-Sparse FlashAttention

We extend FlashAttention to approximate attention:
we propose block-sparse FlashAttention, whose IO
complexity is smaller than FlashAttention by a factor proportional to the
sparsity.

Given inputs 𝐐,𝐊,𝐕∈ℝN×d\mathbf{Q},\mathbf{K},\mathbf{V}\in\mathbb{R}^{N\times d} and a mask matrix
𝐌~∈{0,1}N×N\tilde{\mathbf{M}}\in\{0,1\}^{N\times N}, we want to compute:

𝐒=𝐐𝐊⊤∈ℝN×N,𝐏=softmax⁡(𝐒⊙𝟙𝐌~)∈ℝN×N,𝐎=𝐏𝐕∈ℝN×d,\mathbf{S}=\mathbf{Q}\mathbf{K}^{\top}\in\mathbb{R}^{N\times N},\quad\mathbf{P}=\mathrm{softmax}(\mathbf{S}\odot\mathbb{1}_{\tilde{\mathbf{M}}})\in\mathbb{R}^{N\times N},\quad\mathbf{O}=\mathbf{P}\mathbf{V}\in\mathbb{R}^{N\times d},

where (𝐒⊙𝟙𝐌~)k​l=𝐒k​l(\mathbf{S}\odot\mathbb{1}_{\tilde{\mathbf{M}}})_{kl}=\mathbf{S}_{kl} if
𝐌~k​l=1\tilde{\mathbf{M}}_{kl}=1 and −∞-\infty if 𝐌k​l=0\mathbf{M}_{kl}=0.
We require 𝐌~\tilde{\mathbf{M}} to have block form: for some block sizes Br,BcB_{r},B_{c},
for all k,lk,l, 𝐌~k,l=𝐌i​j\tilde{\mathbf{M}}_{k,l}=\mathbf{M}_{ij} with
i=⌊k/Br⌋,j=⌊l/Bc⌋i=\lfloor k/B_{r}\rfloor,j=\lfloor l/B_{c}\rfloor for some 𝐌∈{0,1}N/Br×N/Bc\mathbf{M}\in\{0,1\}^{N/B_{r}\times N/B_{c}}.

Given a predefined block sparsity mask 𝐌∈{0,1}N/Br×N/Bc\mathbf{M}\in\{0,1\}^{N/B_{r}\times N/B_{c}} we can
easily adapt Algorithm 1 to only compute the nonzero blocks of the
attention matrix.
The algorithm is identical to Algorithm 1, except we skip zero
blocks.
We reproduce the algorithm description in Algorithm 5 in
Appendix B.

We also analyze the IO complexity of block-sparse FlashAttention.

Proposition 4.

Let NN be the sequence length, dd be the head dimension, and MM be size of
SRAM with d≤M≤N​dd\leq M\leq Nd.
Block-sparse FlashAttention (Algorithm 5) requires
Θ⁡(N​d+N2​d2​M−1​s)\Theta(Nd+N^{2}d^{2}M^{-1}s) HBM accesses where ss is the
fraction of nonzero blocks in the block-sparsity mask.

We see that applying block-sparsity yields a direct improvement by the sparsity to the larger term in the IO
complexity.
For large sequence lengths NN, ss is often set to
N−1/2N^{-1/2} [11] or
N−1​log⁡NN^{-1}\log N [92, 3, 17], resulting in Θ⁡(N​N)\Theta(N\sqrt{N}) or
Θ⁡(N​log⁡N)\Theta(N\log N) IO complexity.
For downstream experiments, we use the fixed butterfly sparsity
pattern [17], which has been shown to be able to approximate
arbitrary sparsity [16].

In Fig. 2 (right), we validate that as the sparsity increases, the
runtime of block-sparse FlashAttention improves proportionally.
On the LRA benchmark, block-sparse FlashAttention achieves 2.8×\times
speedup, while performing on par with standard attention (Section 4).

## 4 Experiments

We evaluate the impact of using FlashAttention to train Transformer models.
We validate two claims about training time and model accuracy, and report attention runtime and memory benchmarks.

- •

Training Speed. FlashAttention outperforms the MLPerf 1.1 [58] speed record for BERT by 15%, and speeds up GPT-2 up to 3×\times over HuggingFace [87] and 1.8×1.8\times over Megatron [77] over standard Transformers.
FlashAttention speeds up the long-range
arena (LRA) benchmark 2.4×\times.

- •

Quality. FlashAttention scales Transformers to longer sequences, yielding higher quality. FlashAttention trains GPT-2 with context length 4K faster
than Megatron trains GPT-2 with context length 1K, while
achieving 0.7 better perplexity.
Modeling longer sequences yields 6.4 points of lift on two long-document classification tasks.
Finally, FlashAttention yields the first Transformer that can achieve
better-than-random performance on the challenging Path-X task (sequence
length 16K), and block-sparse FlashAttention yields the first sequence model that we know of that can achieve better-than-random performance on Path-256 (sequence length 64K).

- •

Benchmarking Attention. We measure the runtime and memory performance of FlashAttention and block-sparse FlashAttention based on sequence length.
We confirm that the memory footprint of FlashAttention scales linearly with seq. length and is up to 3×\times faster than standard attention for common seq. lengths (up to 2K).
We confirm that runtime of block-sparse FlashAttention scales linearly in seq. length and is faster than all existing approximate attention baselines.

Additional experiment details are in Appendix E.

### 4.1 Faster Models with FlashAttention

BERT.

FlashAttention yields the fastest single-node BERT training speed that we know of.
We train a BERT-large [22] model
with FlashAttention on Wikipedia.
Table 1 compares our training time to the implementation from Nvidia that set the
training speed record for MLPerf 1.1 [58].
Our implementation is 15% faster.

Table 1: Training time of BERT-large,
starting
from the same initialization provided by the MLPerf benchmark,
to reach the
target accuracy of 72.0% on masked language modeling.
Averaged over 10 runs on 8×\timesA100 GPUs.

BERT Implementation
Training time (minutes)

Nvidia MLPerf 1.1 [58]
20.0 ±\pm 1.5

FlashAttention (ours)
17.4 ±\pm 1.4

GPT-2.

FlashAttention yields faster training times for GPT-2 [67] on the large OpenWebtext dataset [32] than the widely used HuggingFace [87] and Megatron-LM [77] implementations.
Table 2 shows up to 3×\times end-to-end speedup compared to Huggingface
and 1.7×\times speedup compared to Megatron-LM.
FlashAttention achieves the same perplexity as the other two
implementations, as we do not change the model definition.
Appendix E includes plots of the validation perplexity throughout training,
confirming that FlashAttention is as numerically stable as the baselines
and produces the same training / validation curves.

Table 2: GPT-2 small and medium using FlashAttention achieve up to 3×\times speed up compared to
Huggingface implementation and up to 1.7×\times compared to Megatron-LM.
Training time reported on 8×\timesA100s GPUs.

Model implementations
OpenWebText (ppl)
Training time (speedup)

GPT-2 small - Huggingface [87]
18.2
9.5 days (1.0×\times)

GPT-2 small - Megatron-LM [77]
18.2
4.7 days (2.0×\times)

GPT-2 small - FlashAttention
18.2
2.7 days (3.5×\times)

GPT-2 medium - Huggingface [87]
14.2
21.0 days (1.0×\times)

GPT-2 medium - Megatron-LM [77]
14.3
11.5 days (1.8×\times)

GPT-2 medium - FlashAttention
14.3
6.9 days (3.0×\times)

Long-range Arena.

We compare vanilla Transformer (with either standard implementation or FlashAttention)
on the long-range arena (LRA [80]) benchmark.
We measure accuracy, throughput, and training time of all models.
Each task has a different sequence length varying between 1024 and 4096.
We follow the implementation and experimental setting
in Tay et al. [80]and Xiong et al. [90].33
3

LRA accuracy
results are known to be highly dependent on the tuning
procedure [90].
Our reproduced baselines perform better than as reported in the original
comparison [80].
Table 3 shows that FlashAttention achieves up 2.4×\times
speed-up compared to standard attention.
Block-sparse FlashAttention is faster than all of the approximate attention methods that we have
tested.

Table 3: The performance of standard attention, FlashAttention, block-sparse
FlashAttention, and approximate attention baselines on the Long-Range-Arena benchmarks.

Models
ListOps
Text
Retrieval
Image
Pathfinder
Avg
Speedup

Transformer
36.0
63.6
81.6
42.3
72.7
59.3
-

FlashAttention
37.6
63.9
81.4
43.5
72.7
59.8
2.4×\times

Block-sparse FlashAttention
37.0
63.0
81.3
43.6
73.3
59.6
2.8×\times

Linformer [84]
35.6
55.9
77.7
37.8
67.6
54.9
2.5×\times

Linear Attention [50]
38.8
63.2
80.7
42.6
72.5
59.6
2.3×\times

Performer [12]
36.8
63.6
82.2
42.1
69.9
58.9
1.8×\times

Local Attention [80]
36.1
60.2
76.7
40.6
66.6
56.0
1.7×\times

Reformer [51]
36.5
63.8
78.5
39.6
69.4
57.6
1.3×\times

Smyrf [19]
36.1
64.1
79.0
39.6
70.5
57.9
1.7×\times

### 4.2 Better Models with Longer Sequences

Language Modeling with Long Context.

The runtime and memory-efficiency of FlashAttention allow us to increase the context length of
GPT-2 by 4×\times while still running faster than the optimized
implementation from Megatron-LM.
Table 4 shows that that GPT-2 with FlashAttention and
context length 4K is still 30% faster than GPT-2 from Megatron with context
length 1K, while achieving 0.7 better perplexity.

Table 4: GPT-2 small with FlashAttention, with 4×\times larger context
length compared to Megatron-LM, is still 30% faster while achieving 0.7
better perplexity. Training time on 8×\timesA100 GPUs is reported.

Model implementations
Context length
OpenWebText (ppl)
Training time (speedup)

GPT-2 small - Megatron-LM
1k
18.2
4.7 days (1.0×\times)

GPT-2 small - FlashAttention
1k
18.2
2.7 days (1.7×\times)

GPT-2 small - FlashAttention
2k
17.6
3.0 days (1.6×\times)

GPT-2 small - FlashAttention
4k
17.5
3.6 days (1.3×\times)

Long Document Classification.

Training Transformers with longer sequences with FlashAttention improves performance on the MIMIC-III [47] and ECtHR [6, 7] datasets.
MIMIC-III contains intensive care unit patient discharge summaries, each annotated with multiple labels.
ECtHR contains legal cases from the European Court of Human Rights, each of which is mapped to articles of the Convention of Human Rights that were allegedly violaged.
Both of these datasets contain very long text documents; the average number of tokens in MIMIC is 2,395 tokens, and the longest document contains 14,562 tokens, while the average and longest numbers in ECtHR are 2,197 and 49,392, respectively.

[Truncated for concise benchmark corpus]

