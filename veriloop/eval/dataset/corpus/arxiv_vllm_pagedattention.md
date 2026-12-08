# vLLM PagedAttention (arXiv:2309.06180)

Efficient Memory Management for Large Language Model Serving with PagedAttention

Title:

Content selection saved. Describe the issue below:

Description:

arXiv is now an independent nonprofit!
Learn more
×

License: CC BY 4.0

arXiv:2309.06180v1 [cs.LG] 12 Sep 2023

# Efficient Memory Management for Large Language Model Serving with PagedAttention

Conference: ACM SIGOPS 29th Symposium on Operating Systems Principles; October 23–26, 2023; Koblenz, GermanyACM SIGOPS 29th Symposium on Operating Systems Principles (SOSP ’23), October 23–26, 2023, Koblenz, GermanyDOI: 10.1145/3600006.3613165ISBN: 979-8-4007-0229-7/23/10

Woosuk Kwon1,∗{}^{\text{1},*} Zhuohan Li1,∗{}^{\text{1},*} Siyuan Zhuang1{}^{\text{1}} Ying Sheng1,2{}^{\text{1},\text{2}} Lianmin Zheng1{}^{\text{1}} Cody Hao Yu3{}^{\text{3}}

Joseph E. Gonzalez1{}^{\text{1}} Hao Zhang4{}^{\text{4}} Ion Stoica1{}^{\text{1}}

Affiliation: 1{}^{\text{1}}UC Berkeley  2{}^{\text{2}}Stanford University  3{}^{\text{3}}Independent Researcher  4{}^{\text{4}}UC San Diego

© , 2023

Abstract.

High throughput serving of large language models (LLMs) requires batching sufficiently many requests at a time.
However, existing systems struggle because the key-value cache (KV cache) memory for each request is huge and grows and shrinks dynamically.
When managed inefficiently, this memory can be significantly wasted by fragmentation and redundant duplication, limiting the batch size.
To address this problem, we propose PagedAttention, an attention algorithm inspired by the classical virtual memory and paging techniques in operating systems.
On top of it, we build vLLM, an LLM serving system that achieves (1) near-zero waste in KV cache memory and (2) flexible sharing of KV cache within and across requests to further reduce memory usage.
Our evaluations show that vLLM improves the throughput of popular LLMs by 2-4×\times with the same level of latency compared to the state-of-the-art systems, such as FasterTransformer and Orca.
The improvement is more pronounced with longer sequences, larger models, and more complex decoding algorithms.
vLLM’s source code is publicly available at https://github.com/vllm-project/vllm.

## 1. Introduction

The emergence of large language models (LLMs) like GPT (OpenAI, 2023b; Brown et al., 2020) and PaLM (Chowdhery et al., 2022) have enabled new applications such as programming assistants (Github, 2022; Chen et al., 2021) and universal chatbots (OpenAI, 2022; Google, 2023) that are starting to profoundly impact our work and daily routines. Many cloud companies (OpenAI, 2020; Services, 2023) are racing to provide these applications as hosted services. However, running these applications is very expensive, requiring a large number of hardware accelerators such as GPUs. According to recent estimates, processing an LLM request can be 10×\times more expensive than a traditional keyword query (Reuters, 2023).
Given these high costs, increasing the throughput—and hence reducing the cost per request—of LLM serving systems is becoming more important.

††

∗Equal contribution.

At the core of LLMs lies an autoregressive Transformer model (Vaswani et al., 2017).
This model generates words (tokens), one at a time, based on the input (prompt) and the previous sequence of the output’s tokens it has generated so far.
For each request, this expensive process is repeated until the model outputs a termination token.
This sequential generation process makes the workload memory-bound, underutilizing the computation power of GPUs and limiting the serving throughput.

Figure 1. Left: Memory layout when serving an LLM with 13B parameters on NVIDIA A100. The parameters (gray) persist in GPU memory throughout serving. The memory for the KV cache (red) is (de)allocated per serving request. A small amount of memory (yellow) is used ephemerally for activation.
Right:
vLLM smooths out the rapid growth curve of KV cache memory seen in existing systems (NVIDIA, 2023a; Yu et al., 2022), leading to a notable boost in serving throughput.

Improving the throughput is possible by batching multiple requests together.
However, to process many requests in a batch, the memory space for each request should be efficiently managed.
For example, Fig. 1 (left) illustrates the memory distribution for a 13B-parameter LLM on an NVIDIA A100 GPU with 40GB RAM.
Approximately 65% of the memory is allocated for the model weights, which remain static during serving.
Close to 30% of the memory is used to store the dynamic states of the requests.
For Transformers, these states consist of the key and value tensors associated with the attention mechanism, commonly referred to as KV cache (Pope et al., 2022), which represent the context from earlier tokens to generate new output tokens in sequence.
The remaining small percentage of memory is used for other data, including activations – the ephemeral tensors created when evaluating the LLM.
Since the model weights are constant and the activations only occupy a small fraction of the GPU memory, the way the KV cache is managed is critical in determining the maximum batch size.
When managed inefficiently, the KV cache memory can significantly limit the batch size and consequently the throughput of the LLM, as illustrated in Fig. 1 (right).

In this paper, we observe that existing LLM serving systems (Yu et al., 2022; NVIDIA, 2023a) fall short of managing the KV cache memory efficiently.
This is mainly because they store the KV cache of a request in contiguous memory space, as most deep learning frameworks (Paszke et al., 2019; Olston et al., 2017) require tensors to be stored in contiguous memory.
However, unlike the tensors in the traditional deep learning workloads, the KV cache has unique characteristics: it dynamically grows and shrinks over time as the model generates new tokens, and its lifetime and length are not known a priori.
These characteristics make the existing systems’ approach significantly inefficient in two ways:

Figure 2. Average percentage of memory wastes in different LLM serving systems during the experiment in §6.2.

First, the existing systems (Yu et al., 2022; NVIDIA, 2023a) suffer from internal and external memory fragmentation.
To store the KV cache of a request in contiguous space, they pre-allocate a contiguous chunk of memory with the request’s maximum length (e.g., 2048 tokens).
This can result in severe internal fragmentation, since the request’s actual length can be much shorter than its maximum length (e.g., Fig. 11).
Moreover, even if the actual length is known a priori, the pre-allocation is still inefficient: As the entire chunk is reserved during the request’s lifetime, other shorter requests cannot utilize any part of the chunk that is currently unused.
Besides, external memory fragmentation can also be significant, since the pre-allocated size can be different for each request.
Indeed, our profiling results in Fig. 2 show that only 20.4% - 38.2% of the KV cache memory is used to store the actual token states in the existing systems.

Second, the existing systems cannot exploit the opportunities for memory sharing.
LLM services often use advanced decoding algorithms, such as parallel sampling and beam search, that generate multiple outputs per request.
In these scenarios, the request consists of multiple sequences that can partially share their KV cache.
However, memory sharing is not possible in the existing systems because the KV cache of the sequences is stored in separate contiguous spaces.

To address the above limitations, we propose PagedAttention , an attention algorithm inspired by the operating system’s (OS) solution to memory fragmentation and sharing: virtual memory with paging.
PagedAttention divides the request’s KV cache into blocks, each of which can contain the attention keys and values of a fixed number of tokens.
In PagedAttention, the blocks for the KV cache are not necessarily stored in contiguous space.
Therefore, we can manage the KV cache in a more flexible way as in OS’s virtual memory: one can think of blocks as pages, tokens as bytes, and requests as processes.
This design alleviates internal fragmentation by using relatively small blocks and allocating them on demand.
Moreover, it eliminates external fragmentation as all blocks have the same size.
Finally, it enables memory sharing at the granularity of a block, across the different sequences associated with the same request or even across the different requests.

In this work, we build vLLM , a high-throughput distributed LLM serving engine on top of PagedAttention that achieves near-zero waste in KV cache memory.
vLLM uses block-level memory management and preemptive request scheduling that are co-designed with PagedAttention.
vLLM supports popular LLMs such as GPT (Brown et al., 2020), OPT (Zhang et al., 2022), and LLaMA (Touvron et al., 2023) with varying sizes, including the ones exceeding the memory capacity of a single GPU.
Our evaluations on various models and workloads show that vLLM improves the LLM serving throughput by 2-4×\times compared to the state-of-the-art systems (Yu et al., 2022; NVIDIA, 2023a), without affecting the model accuracy at all.
The improvements are more pronounced with longer sequences, larger models, and more complex decoding algorithms (§4.3).
In summary, we make the following contributions:

- •

We identify the challenges in memory allocation in serving LLMs and quantify their impact on serving performance.

- •

We propose PagedAttention, an attention algorithm that operates on KV cache stored in non-contiguous paged memory, which is inspired by the virtual memory and paging in OS.

- •

We design and implement vLLM, a distributed LLM serving engine built on top of PagedAttention.

- •

We evaluate vLLM on various scenarios and demonstrate that it substantially outperforms the previous state-of-the-art solutions such as FasterTransformer (NVIDIA, 2023a) and Orca (Yu et al., 2022).

## 2. Background

In this section, we describe the generation and serving procedures of typical LLMs and the iteration-level scheduling used in LLM serving.

### 2.1. Transformer-Based Large Language Models

The task of language modeling is to model the probability of a list of tokens (x1,…,xn).(x_{1},\ldots,x_{n}). Since language has a natural sequential ordering, it is common to factorize the joint probability over the whole sequence as the product of conditional probabilities (a.k.a. autoregressive decomposition (Bengio et al., 2000)):

(1)

P(x)=P(x1)⋅P(x2∣x1)⋯P(xn∣x1,…,xn−1).P(x)=P(x_{1})\cdot P(x_{2}\mid x_{1})\cdots P(x_{n}\mid x_{1},\ldots,x_{n-1}).

Transformers (Vaswani et al., 2017) have become the de facto standard architecture for modeling the probability above at a large scale. The most important component of a Transformer-based language model is its self-attention layers. For an input hidden state sequence (x1,…,xn)∈ℝn×d(x_{1},\ldots,x_{n})\in\mathbb{R}^{n\times d}, a self-attention layer first applies linear transformations on each position ii to get the query, key, and value vectors:

(2)

qi=Wq​xi,ki=Wk​xi,vi=Wv​xi.q_{i}=W_{q}x_{i},\ k_{i}=W_{k}x_{i},\ v_{i}=W_{v}x_{i}.

Then, the self-attention layer computes the attention score ai​ja_{ij} by multiplying the query vector at one position with all the key vectors before it and compute the output oio_{i} as the weighted average over the value vectors:

(3)

ai​j=exp⁡(qi⊤​kj/d)∑t=1iexp⁡(qi⊤​kt/d),oi=∑j=1iai​j​vj.a_{ij}=\frac{\exp(q_{i}^{\top}k_{j}/\sqrt{d})}{\sum_{t=1}^{i}\exp(q_{i}^{\top}k_{t}/\sqrt{d})},\ o_{i}=\sum_{j=1}^{i}a_{ij}v_{j}.

Besides the computation in Eq. 4, all other components in the Transformer model, including the embedding layer, feed-forward layer, layer normalization (Ba et al., 2016), residual connection (He et al., 2016), output logit computation, and the query, key, and value transformation in Eq. 2, are all applied independently position-wise in a form of
yi=f⁡(xi).y_{i}=f(x_{i}).

### 2.2. LLM Service & Autoregressive Generation

Once trained, LLMs are often deployed as a conditional generation service (e.g., completion API (OpenAI, 2020) or chatbot (OpenAI, 2022; Google, 2023)). A request to an LLM service provides a list of input prompt tokens (x1,…,xn),(x_{1},\ldots,x_{n}), and the LLM service generates a list of output tokens (xn+1,…,xn+T)(x_{n+1},\ldots,x_{n+T}) according to Eq. 1. We refer to the concatenation of the prompt and output lists as sequence.

Due to the decomposition in Eq. 1, the LLM can only sample and generate new tokens one by one, and the generation process of each new token depends on all the previous tokens in that sequence, specifically their key and value vectors. In this sequential generation process, the key and value vectors of existing tokens are often cached for generating future tokens, known as KV cache. Note that the KV cache of one token depends on all its previous tokens. This means that the KV cache of the same token appearing at different positions in a sequence will be different.

Given a request prompt, the generation computation in the LLM service can be decomposed into two phases:

The prompt phase takes the whole user prompt (x1,…,xn)(x_{1},\ldots,x_{n}) as input and computes the probability of the first new token P⁡(xn+1∣x1,…,xn)P(x_{n+1}\mid x_{1},\ldots,x_{n}). During this process, also generates the key vectors k1,…,knk_{1},\ldots,k_{n} and value vectors v1,…,vnv_{1},\ldots,v_{n}.
Since prompt tokens x1,…,xnx_{1},\ldots,x_{n} are all known, the computation of the prompt phase can be parallelized using matrix-matrix multiplication operations.
Therefore, this phase can efficiently use the parallelism inherent in GPUs.

The autoregressive generation phase generates the remaining new tokens sequentially.
At iteration tt, the model takes one token xn+tx_{n+t} as input and computes the probability P⁡(xn+t+1∣x1,…,xn+t)P(x_{n+t+1}\mid x_{1},\ldots,x_{n+t}) with the key vectors k1,…,kn+tk_{1},\ldots,k_{n+t} and value vectors v1,…,vn+tv_{1},\ldots,v_{n+t}. Note that the key and value vectors at positions 11 to n+t−1n+t-1 are cached at previous iterations, only the new key and value vector kn+tk_{n+t} and vn+tv_{n+t} are computed at this iteration. This phase completes either when the sequence reaches a maximum length (specified by users or limited by LLMs) or when an end-of-sequence (<eos>) token is emitted.
The computation at different iterations cannot be parallelized due to the data dependency and often uses matrix-vector multiplication, which is less efficient.
As a result, this phase severely underutilizes GPU computation and becomes memory-bound, being responsible for most portion of the latency of a single request.

Figure 3. KV cache memory management in existing systems. Three types of memory wastes – reserved, internal fragmentation, and external fragmentation – exist that prevent other requests from fitting into the memory. The token in each memory slot represents its KV cache. Note the same tokens can have different KV cache when at different positions.

### 2.3. Batching Techniques for LLMs

The compute utilization in serving LLMs can be improved by batching multiple requests.
Because the requests share the same model weights, the overhead of moving weights is amortized across the requests in a batch, and can be overwhelmed by the computational overhead when the batch size is sufficiently large.
However, batching the requests to an LLM service is non-trivial for two reasons.
First, the requests may arrive at different times.
A naive batching strategy would either make earlier requests wait for later ones or delay the incoming requests until earlier ones finish, leading to significant queueing delays.
Second, the requests may have vastly different input and output lengths (Fig. 11).
A straightforward batching technique would pad the inputs and outputs of the requests to equalize their lengths, wasting GPU computation and memory.

To address this problem, fine-grained batching mechanisms, such as cellular batching (Gao et al., 2018) and iteration-level scheduling (Yu et al., 2022), have been proposed.
Unlike traditional methods that work at the request level, these techniques operate at the iteration level.
After each iteration, completed requests are removed from the batch, and new ones are added.
Therefore, a new request can be processed after waiting for a single iteration, not waiting for the entire batch to complete.
Moreover, with special GPU kernels, these techniques eliminate the need to pad the inputs and outputs.
By reducing the queueing delay and the inefficiencies from padding, the fine-grained batching mechanisms significantly increase the throughput of LLM serving.

## 3. Memory Challenges in LLM Serving

Although fine-grained batching reduces the waste of computing and enables requests to be batched in a more flexible way,
the number of requests that can be batched together is still constrained by GPU memory capacity, particularly the space allocated to store the KV cache.
In other words, the serving system’s throughput is memory-bound.
Overcoming this memory-bound requires addressing the following challenges in the memory management:

Large KV cache. The KV Cache size grows quickly with the number of requests. As an example, for the 13B parameter OPT model (Zhang et al., 2022), the KV cache of a single token demands 800 KB of space, calculated as 22 (key and value vectors) × 5120\times\ 5120 (hidden state size) × 40\times\ 40 (number of layers) × 2\times\ 2 (bytes per FP16). Since OPT can generate sequences up to 2048 tokens, the memory required to store the KV cache of one request can be as much as 1.6 GB. Concurrent GPUs have memory capacities in the tens of GBs. Even if all available memory was allocated to KV cache, only a few tens of requests could be accommodated. Moreover, inefficient memory management can further decrease the batch size, as shown in Fig. 2.
Additionally, given the current trends, the GPU’s computation speed grows faster than the memory capacity (Gholami et al., 2021). For example, from NVIDIA A100 to H100, The FLOPS increases by more than 2x, but the GPU memory stays at 80GB maximum. Therefore, we believe the memory will become an increasingly significant bottleneck.

Complex decoding algorithms.
LLM services offer a range of decoding algorithms for users to select from, each with varying implications for memory management complexity. For example, when users request multiple random samples from a single input prompt, a typical use case in program suggestion (Github, 2022), the KV cache of the prompt part, which accounts for 12% of the total KV cache memory in our experiment (§6.3), can be shared to minimize memory usage. On the other hand, the KV cache during the autoregressive generation phase should remain unshared due to the different sample results and their dependence on context and position.
The extent of KV cache sharing depends on the specific decoding algorithm employed. In more sophisticated algorithms like beam search (Sutskever et al., 2014), different request beams can share larger portions (up to 55% memory saving, see §6.3) of their KV cache, and the sharing pattern evolves as the decoding process advances.

Scheduling for unknown input & output lengths. The requests to an LLM service exhibit variability in their input and output lengths. This requires the memory management system to accommodate a wide range of prompt lengths. In addition, as the output length of a request grows at decoding, the memory required for its KV cache also expands and may exhaust available memory for incoming requests or ongoing generation for existing prompts. The system needs to make scheduling decisions, such as deleting or swapping out the KV cache of some requests from GPU memory.

### 3.1. Memory Management in Existing Systems

Since most operators in current deep learning frameworks (Paszke et al., 2019; Olston et al., 2017) require tensors to be stored in contiguous memory, previous LLM serving systems (Yu et al., 2022; NVIDIA, 2023a) also store the KV cache of one request as a contiguous tensor across the different positions. Due to the unpredictable output lengths from the LLM, they statically allocate a chunk of memory for a request based on the request’s maximum possible sequence length, irrespective of the actual input or eventual output length of the request.

Fig. 3 illustrates two requests: request A with 2048 maximum possible sequence length and request B with a maximum of 512. The chunk pre-allocation scheme in existing systems has three primary sources of memory wastes: reserved slots for future tokens, internal fragmentation due to over-provisioning for potential maximum sequence lengths, and external fragmentation from the memory allocator like the buddy allocator. The external fragmentation will never be used for generated tokens, which is known before serving a request. Internal fragmentation also remains unused, but this is only realized after a request has finished sampling. They are both pure memory waste.
Although the reserved memory is eventually used, reserving this space for the entire request’s duration, especially when the reserved space is large, occupies the space that could otherwise be used to process other requests. We visualize the average percentage of memory wastes in our experiments in Fig. 2, revealing that the actual effective memory in previous systems can be as low as 20.4%.

Although compaction (Wang et al., 2022b) has been proposed as a potential solution to fragmentation, performing compaction in a performance-sensitive LLM serving system is impractical due to the massive KV cache. Even with compaction, the pre-allocated chunk space for each request prevents memory sharing specific to decoding algorithms in existing memory management systems.

## 4. Method

Figure 4. vLLM system overview.

In this work, we develop a new attention algorithm, PagedAttention , and build an LLM serving engine, vLLM , to tackle the challenges outlined in §3. The architecture of vLLM is shown in Fig. 4. vLLM adopts a centralized scheduler to coordinate the execution of distributed GPU workers. The KV cache manager effectively manages the KV cache in a paged fashion, enabled by PagedAttention. Specifically, the KV cache manager manages the physical KV cache memory on the GPU workers through the instructions sent by the centralized scheduler.

Next, We describe the PagedAttention algorithm in §4.1. With that, we show the design of the KV cache manager in §4.2 and how it facilitates PagedAttention in §4.3, respectively. Then, we show how this design facilitates effective memory management for various decoding methods (§4.4) and handles the variable length input and output sequences (§4.5). Finally, we show how the system design of vLLM works in a distributed setting (§4.6).

### 4.1. PagedAttention

To address the memory challenges in §3, we introduce PagedAttention , an attention algorithm inspired by the classic idea of paging (Kilburn et al., 1962) in operating systems. Unlike the traditional attention algorithms, PagedAttention allows storing continuous keys and values in non-contiguous memory space. Specifically, PagedAttention partitions the KV cache of each sequence into KV blocks. Each block contains the key and value vectors for a fixed number of tokens,11
1

In Transformer, each token has a set of key and value vectors across layers and attention heads within a layer. All the key and value vectors can be managed together within a single KV block, or the key and value vectors at different heads and layers can each have a separate block and be managed in separate block tables. The two designs have no performance difference and we choose the second one for easy implementation. which we denote as KV block size (BB). Denote the key block Kj=(k(j−1)​B+1,…,kj​B)K_{j}=(k_{(j-1)B+1},\ldots,k_{jB}) and value block Vj=(v(j−1)​B+1,…,vj​B).V_{j}=(v_{(j-1)B+1},\ldots,v_{jB}). The attention computation in Eq. 4 can be transformed into the following block-wise computation:

(4)

Ai​j=exp⁡(qi⊤​Kj/d)∑t=1⌈i/B⌉exp⁡(qi⊤​Kt​𝟏/d),oi=∑j=1⌈i/B⌉Vj​Ai​j⊤,A_{ij}=\frac{\exp(q_{i}^{\top}K_{j}/\sqrt{d})}{\sum_{t=1}^{\lceil i/B\rceil}\exp(q_{i}^{\top}K_{t}\mathbf{1}/\sqrt{d})},\ o_{i}=\sum_{j=1}^{\lceil i/B\rceil}V_{j}A_{ij}^{\top},

where Ai​j=(ai,(j−1)​B+1,…,ai,j​B)A_{ij}=(a_{i,(j-1)B+1},\ldots,a_{i,jB}) is the row vector of attention score on jj-th KV block.

During the attention computation, the PagedAttention kernel identifies and fetches different KV blocks separately. We show an example of PagedAttention in Fig. 5: The key and value vectors are spread across three blocks, and the three blocks are not contiguous on the physical memory. At each time, the kernel multiplies the query vector qiq_{i} of the query token (“forth”) and the key vectors KjK_{j} in a block (e.g., key vectors of “Four score and seven” for block 0) to compute the attention score Ai​j,A_{ij}, and later multiplies Ai​jA_{ij} with the value vectors VjV_{j} in a block to derive the final attention output oi.o_{i}.

In summary, the PagedAttention algorithm allows the KV blocks to be stored in non-contiguous physical memory, which enables more flexible paged memory management in vLLM.

Figure 5. Illustration of the PagedAttention algorithm, where the attention key and values vectors are stored as non-contiguous blocks in the memory.

### 4.2. KV Cache Manager

The key idea behind vLLM’s memory manager is analogous to the virtual memory (Kilburn et al., 1962) in operating systems. OS partitions memory into fixed-sized pages and maps user programs’ logical pages to physical pages. Contiguous logical pages can correspond to non-contiguous physical memory pages, allowing user programs to access memory as though it were contiguous. Moreover, physical memory space needs not to be fully reserved in advance, enabling the OS to dynamically allocate physical pages as needed. vLLM uses the ideas behind virtual memory to manage the KV cache in an LLM service. Enabled by PagedAttention, we organize the KV cache as fixed-size KV blocks, like pages in virtual memory.

A request’s KV cache is represented as a series of logical KV blocks, filled from left to right as new tokens and their KV cache are generated.
The last KV block’s unfilled positions are reserved for future generations.
On GPU workers, a block engine allocates a contiguous chunk of GPU DRAM and divides it into physical KV blocks (this is also done on CPU RAM for swapping; see §4.5). The KV block manager also maintains block tables—the mapping between logical and physical KV blocks of each request. Each block table entry records the corresponding physical blocks of a logical block and the number of filled positions. Separating logical and physical KV blocks allows vLLM to dynamically grow the KV cache memory without reserving it for all positions in advance, which eliminates most memory waste in existing systems, as in Fig. 2.

### 4.3. Decoding with PagedAttention and vLLM

Figure 6. Block table translation in vLLM.

Next, we walk through an example, as in Fig. 6, to demonstrate how vLLM executes PagedAttention and manages the memory during the decoding process of a single input sequence: \small1⃝ As in OS’s virtual memory, vLLM does not require reserving the memory for the maximum possible generated sequence length initially.
Instead, it reserves only the necessary KV blocks to accommodate the KV cache generated during prompt computation. In this case, The prompt has 7 tokens, so vLLM maps the first 2 logical KV blocks (0 and 1) to 2 physical KV blocks (7 and 1, respectively). In the prefill step, vLLM generates the KV cache of the prompts and the first output token with a conventional self-attention algorithm (e.g., (Dao et al., 2022)). vLLM then stores the KV cache of the first 4 tokens in logical block 0 and the following 3 tokens in logical block 1. The remaining slot is reserved for the subsequent autoregressive generation phase.
\small2⃝ In the first autoregressive decoding step, vLLM generates the new token with the PagedAttention algorithm on physical blocks 7 and 1. Since one slot remains available in the last logical block, the newly generated KV cache is stored there, and the block table’s #filled record is updated. \small3⃝ At the second decoding step, as the last logical block is full, vLLM stores the newly generated KV cache in a new logical block; vLLM allocates a new physical block (physical block 3) for it and stores this mapping in the block table.

Globally, for each decoding iteration, vLLM first selects a set of candidate sequences for batching (more in §4.5), and allocates the physical blocks for the newly required logical blocks. Then, vLLM concatenates all the input tokens of the current iteration (i.e., all tokens for prompt phase requests and the latest tokens for generation phase requests) as one sequence and feeds it into the LLM. During LLM’s computation, vLLM uses the PagedAttention kernel to access the previous KV cache stored in the form of logical KV blocks and saves the newly generated KV cache into the physical KV blocks.
Storing multiple tokens within a KV block (block size > 1) enables the PagedAttention kernel to process the KV cache across more positions in parallel, thus increasing the hardware utilization and reducing latency. However, a larger block size also increases memory fragmentation. We study the effect of block size in §7.2.

Again, vLLM dynamically assigns new physical blocks to logical blocks as more tokens and their KV cache are generated. As all the blocks are filled from left to right and a new physical block is only allocated when all previous blocks are full, vLLM limits all the memory wastes for a request within one block, so it can effectively utilize all the memory, as shown in Fig. 2. This allows more requests to fit into memory for batching—hence improving the throughput. Once a request finishes its generation, its KV blocks can be freed to store the KV cache of other requests.
In Fig. 7, we show an example of vLLM managing the memory for two sequences. The logical blocks of the two sequences are mapped to different physical blocks within the space reserved by the block engine in GPU workers. The neighboring logical blocks of both sequences do not need to be contiguous in physical GPU memory and the space of physical blocks can be effectively utilized by both sequences.

Figure 7. Storing the KV cache of two requests at the same time in vLLM.

### 4.4. Application to Other Decoding Scenarios

§4.3 shows how PagedAttention and vLLM handle basic decoding algorithms, such as greedy decoding and sampling, that take one user prompt as input and generate a single output sequence. In many successful LLM applications (Github, 2022; OpenAI, 2020), an LLM service must offer more complex decoding scenarios that exhibit complex accessing patterns and more opportunities for memory sharing. We show the general applicability of vLLM on them in this section.

Parallel sampling.
In LLM-based program assistants (Chen et al., 2021; Github, 2022), an LLM generates multiple sampled outputs for a single input prompt; users can choose a favorite output from various candidates.
So far we have implicitly assumed that a request generates a single sequence. In the remainder of this paper, we assume the more general case in which a request generates multiple sequences.
In parallel sampling, one request includes multiple samples sharing the same input prompt, allowing the KV cache of the prompt to be shared as well. Via its PagedAttention and paged memory management, vLLM can realize this sharing easily and save memory.

Fig. 8 shows an example of parallel decoding for two outputs.
Since both outputs share the same prompt, we only reserve space for one copy of the prompt’s state at the prompt phase; the logical blocks for the prompts of both sequences are mapped to the same physical blocks: the logical block 0 and 1 of both sequences are mapped to physical blocks 7 and 1, respectively.
Since a single physical block can be mapped to multiple logical blocks, we introduce a reference count for each physical block. In this case, the reference counts for physical blocks 7 and 1 are both 2. At the generation phase, the two outputs sample different output tokens and need separate storage for KV cache.
vLLM implements a copy-on-write mechanism at the block granularity for the physical blocks that need modification by multiple sequences, similar to the copy-on-write technique in OS virtual memory (e.g., when forking a process).
Specifically, in Fig. 8, when sample A1 needs to write to its last logical block (logical block 1), vLLM recognizes that the reference count of the corresponding physical block (physical block 1) is greater than 1; it allocates a new physical block (physical block 3), instructs the block engine to copy the information from physical block 1, and decreases the reference count to 1. Next, when sample A2 writes to physical block 1, the reference count is already reduced to 1; thus A2 directly writes its newly generated KV cache to physical block 1.

In summary, vLLM enables the sharing of most of the space used to store the prompts’ KV cache across multiple output samples, with the exception of the final logical block, which is managed by a copy-on-write mechanism. By sharing physical blocks across multiple samples, memory usage can be greatly reduced, especially for long input prompts.

Figure 8. Parallel sampling example.

Beam search. In LLM tasks like machine translation (Wu et al., 2016), the users expect the top-kk most appropriate translations output by the LLM. Beam search (Sutskever et al., 2014) is widely used to decode the most probable output sequence from an LLM, as it mitigates the computational complexity of fully traversing the sample space.
The algorithm relies on the beam width parameter kk, which determines the number of top candidates retained at every step. During decoding, beam search expands each candidate sequence in the beam by considering all possible tokens, computes their respective probabilities using the LLM, and retains the top-kk most probable sequences out of k⋅|V|k\cdot|V| candidates, where |V||V| is the vocabulary size.

Figure 9. Beam search example.

Unlike parallel decoding, beam search facilities sharing not only the initial prompt blocks but also other blocks across different candidates, and the sharing patterns dynamically change as the decoding process advances, similar to the process tree in the OS created by compound forks.

[Truncated for concise benchmark corpus]

