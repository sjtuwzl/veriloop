# DeepSeek-V3 Technical Report (arXiv:2412.19437)

DeepSeek-V3 Technical Report

Title:

Content selection saved. Describe the issue below:

Description:

arXiv is now an independent nonprofit!
Learn more
×

License: arXiv.org perpetual non-exclusive license

arXiv:2412.19437v2 [cs.CL] 18 Feb 2025

\reportnumber

001

# DeepSeek-V3 Technical Report

DeepSeek-AI

research@deepseek.com

Abstract

We present DeepSeek-V3, a strong Mixture-of-Experts (MoE) language model with 671B total parameters with 37B activated for each token.
To achieve efficient inference and cost-effective training, DeepSeek-V3 adopts Multi-head Latent Attention (MLA) and DeepSeekMoE architectures, which were thoroughly validated in DeepSeek-V2.
Furthermore, DeepSeek-V3 pioneers an auxiliary-loss-free strategy for load balancing and sets a multi-token prediction training objective for stronger performance.
We pre-train DeepSeek-V3 on 14.8 trillion diverse and high-quality tokens, followed by Supervised Fine-Tuning and Reinforcement Learning stages to fully harness its capabilities.
Comprehensive evaluations reveal that DeepSeek-V3 outperforms other open-source models and achieves performance comparable to leading closed-source models.
Despite its excellent performance, DeepSeek-V3 requires only 2.788M H800 GPU hours for its full training.
In addition, its training process is remarkably stable.
Throughout the entire training process, we did not experience any irrecoverable loss spikes or perform any rollbacks.
The model checkpoints are available at https://github.com/deepseek-ai/DeepSeek-V3.

Figure 1:
Benchmark performance of DeepSeek-V3 and its counterparts.

## 1 Introduction

In recent years, Large Language Models (LLMs) have been undergoing rapid iteration and evolution (OpenAI, 2024a; Anthropic, 2024; Google, 2024), progressively diminishing the gap towards Artificial General Intelligence (AGI).
Beyond closed-source models, open-source models, including DeepSeek series (DeepSeek-AI, 2024b; DeepSeek-AI, 2024c; Guo et al., 2024; DeepSeek-AI, 2024a), LLaMA series (Touvron et al., 2023a; Touvron et al., 2023b; AI@Meta, 2024a; AI@Meta, 2024b), Qwen series (Qwen, 2023; Qwen, 2024a; Qwen, 2024b), and Mistral series (Jiang et al., 2023; Mistral, 2024), are also making significant strides, endeavoring to close the gap with their closed-source counterparts.
To further push the boundaries of open-source model capabilities, we scale up our models and introduce DeepSeek-V3, a large Mixture-of-Experts (MoE) model with 671B parameters, of which 37B are activated for each token.

With a forward-looking perspective, we consistently strive for strong model performance and economical costs.
Therefore, in terms of architecture, DeepSeek-V3 still adopts Multi-head Latent Attention (MLA) (DeepSeek-AI, 2024c) for efficient inference and DeepSeekMoE (Dai et al., 2024) for cost-effective training.
These two architectures have been validated in DeepSeek-V2 (DeepSeek-AI, 2024c), demonstrating their capability to maintain robust model performance while achieving efficient training and inference.
Beyond the basic architecture, we implement two additional strategies to further enhance the model capabilities.
Firstly, DeepSeek-V3 pioneers an auxiliary-loss-free strategy (Wang et al., 2024a) for load balancing, with the aim of minimizing the adverse impact on model performance that arises from the effort to encourage load balancing.
Secondly, DeepSeek-V3 employs a multi-token prediction training objective, which we have observed to enhance the overall performance on evaluation benchmarks.

In order to achieve efficient training, we support the FP8 mixed precision training and implement comprehensive optimizations for the training framework.
Low-precision training has emerged as a promising solution for efficient training (Kalamkar et al., 2019; Narang et al., 2017; Peng et al., 2023b; Dettmers et al., 2022), its evolution being closely tied to advancements in hardware capabilities (Micikevicius et al., 2022; Luo et al., 2024; Rouhani et al., 2023a).
In this work, we introduce an FP8 mixed precision training framework and, for the first time, validate its effectiveness on an extremely large-scale model.
Through the support for FP8 computation and storage, we achieve both accelerated training and reduced GPU memory usage.
As for the training framework, we design the DualPipe algorithm for efficient pipeline parallelism, which has fewer pipeline bubbles and hides most of the communication during training through computation-communication overlap.
This overlap ensures that, as the model further scales up, as long as we maintain a constant computation-to-communication ratio, we can still employ fine-grained experts across nodes while achieving a near-zero all-to-all communication overhead.
In addition, we also develop efficient cross-node all-to-all communication kernels to fully utilize InfiniBand (IB) and NVLink bandwidths.
Furthermore, we meticulously optimize the memory footprint, making it possible to train DeepSeek-V3 without using costly tensor parallelism.
Combining these efforts, we achieve high training efficiency.

During pre-training, we train DeepSeek-V3 on 14.8T high-quality and diverse tokens.
The pre-training process is remarkably stable.
Throughout the entire training process, we did not encounter any irrecoverable loss spikes or have to roll back.
Next, we conduct a two-stage context length extension for DeepSeek-V3. In the first stage, the maximum context length is extended to 32K, and in the second stage, it is further extended to 128K.
Following this, we conduct post-training, including Supervised Fine-Tuning (SFT) and Reinforcement Learning (RL) on the base model of DeepSeek-V3, to align it with human preferences and further unlock its potential.
During the post-training stage, we distill the reasoning capability from the DeepSeek-R1 series of models, and meanwhile carefully maintain the balance between model accuracy and generation length.

We evaluate DeepSeek-V3 on a comprehensive array of benchmarks.
Despite its economical training costs, comprehensive evaluations reveal that DeepSeek-V3-Base has emerged as the strongest open-source base model currently available, especially in code and math.
Its chat version also outperforms other open-source models and achieves performance comparable to leading closed-source models, including GPT-4o and Claude-3.5-Sonnet, on a series of standard and open-ended benchmarks.

Training Costs
Pre-Training
Context Extension
Post-Training
Total

in H800 GPU Hours
2664K
119K
5K
2788K

in USD
$5.328M
$0.238M
$0.01M
$5.576M

Table 1:
Training costs of DeepSeek-V3, assuming the rental price of H800 is $2 per GPU hour.

Lastly, we emphasize again the economical training costs of DeepSeek-V3, summarized in Table 1, achieved through our optimized co-design of algorithms, frameworks, and hardware.
During the pre-training stage, training DeepSeek-V3 on each trillion tokens requires only 180K H800 GPU hours, i.e., 3.7 days on our cluster with 2048 H800 GPUs.
Consequently, our pre-training stage is completed in less than two months and costs 2664K GPU hours.
Combined with 119K GPU hours for the context length extension and 5K GPU hours for post-training, DeepSeek-V3 costs only 2.788M GPU hours for its full training.
Assuming the rental price of the H800 GPU is $2 per GPU hour, our total training costs amount to only $5.576M.
Note that the aforementioned costs include only the official training of DeepSeek-V3, excluding the costs associated with prior research and ablation experiments on architectures, algorithms, or data.

Our main contribution includes:

Architecture: Innovative Load Balancing Strategy and Training Objective

- •

On top of the efficient architecture of DeepSeek-V2, we pioneer an auxiliary-loss-free strategy for load balancing, which minimizes the performance degradation that arises from encouraging load balancing.

- •

We investigate a Multi-Token Prediction (MTP) objective and prove it beneficial to model performance.
It can also be used for speculative decoding for inference acceleration.

Pre-Training: Towards Ultimate Training Efficiency

- •

We design an FP8 mixed precision training framework and, for the first time, validate the feasibility and effectiveness of FP8 training on an extremely large-scale model.

- •

Through the co-design of algorithms, frameworks, and hardware, we overcome the communication bottleneck in cross-node MoE training, achieving near-full computation-communication overlap.
This significantly enhances our training efficiency and reduces the training costs, enabling us to further scale up the model size without additional overhead.

- •

At an economical cost of only 2.664M H800 GPU hours, we complete the pre-training of DeepSeek-V3 on 14.8T tokens, producing the currently strongest open-source base model.
The subsequent training stages after pre-training require only 0.1M GPU hours.

Post-Training: Knowledge Distillation from DeepSeek-R1

- •

We introduce an innovative methodology to distill reasoning capabilities from the long-Chain-of-Thought (CoT) model, specifically from one of the DeepSeek R1 series models, into standard LLMs, particularly DeepSeek-V3.
Our pipeline elegantly incorporates the verification and reflection patterns of R1 into DeepSeek-V3 and notably improves its reasoning performance.
Meanwhile, we also maintain control over the output style and length of DeepSeek-V3.

Summary of Core Evaluation Results

- •

Knowledge:
(1)
On educational benchmarks such as MMLU, MMLU-Pro, and GPQA, DeepSeek-V3 outperforms all other open-source models, achieving 88.5 on MMLU, 75.9 on MMLU-Pro, and 59.1 on GPQA.
Its performance is comparable to leading closed-source models like GPT-4o and Claude-Sonnet-3.5, narrowing the gap between open-source and closed-source models in this domain.
(2)
For factuality benchmarks, DeepSeek-V3 demonstrates superior performance among open-source models on both SimpleQA and Chinese SimpleQA.
While it trails behind GPT-4o and Claude-Sonnet-3.5 in English factual knowledge (SimpleQA), it surpasses these models in Chinese factual knowledge (Chinese SimpleQA), highlighting its strength in Chinese factual knowledge.

- •

Code, Math, and Reasoning:
(1)
DeepSeek-V3 achieves state-of-the-art performance on math-related benchmarks among all non-long-CoT open-source and closed-source models.
Notably, it even outperforms o1-preview on specific benchmarks, such as MATH-500, demonstrating its robust mathematical reasoning capabilities.
(2)
On coding-related tasks, DeepSeek-V3 emerges as the top-performing model for coding competition benchmarks, such as LiveCodeBench, solidifying its position as the leading model in this domain.
For engineering-related tasks, while DeepSeek-V3 performs slightly below Claude-Sonnet-3.5, it still outpaces all other models by a significant margin, demonstrating its competitiveness across diverse technical benchmarks.

In the remainder of this paper, we first present a detailed exposition of our DeepSeek-V3 model architecture (Section 2).
Subsequently, we introduce our infrastructures, encompassing our compute clusters, the training framework, the support for FP8 training, the inference deployment strategy, and our suggestions on future hardware design.
Next, we describe our pre-training process, including the construction of training data, hyper-parameter settings, long-context extension techniques, the associated evaluations, as well as some discussions (Section 4).
Thereafter, we discuss our efforts on post-training, which include Supervised Fine-Tuning (SFT), Reinforcement Learning (RL), the corresponding evaluations, and discussions (Section 5).
Lastly, we conclude this work, discuss existing limitations of DeepSeek-V3, and propose potential directions for future research (Section 6).

## 2 Architecture

We first introduce the basic architecture of DeepSeek-V3, featured by Multi-head Latent Attention (MLA) (DeepSeek-AI, 2024c) for efficient inference and DeepSeekMoE (Dai et al., 2024) for economical training.
Then, we present a Multi-Token Prediction (MTP) training objective, which we have observed to enhance the overall performance on evaluation benchmarks.
For other minor details not explicitly mentioned, DeepSeek-V3 adheres to the settings of DeepSeek-V2 (DeepSeek-AI, 2024c).

Figure 2:
Illustration of the basic architecture of DeepSeek-V3.
Following DeepSeek-V2, we adopt MLA and DeepSeekMoE for efficient inference and economical training.

### 2.1 Basic Architecture

The basic architecture of DeepSeek-V3 is still within the Transformer (Vaswani et al., 2017) framework.
For efficient inference and economical training, DeepSeek-V3 also adopts MLA and DeepSeekMoE, which have been thoroughly validated by DeepSeek-V2.
Compared with DeepSeek-V2, an exception is that we additionally introduce an auxiliary-loss-free load balancing strategy (Wang et al., 2024a) for DeepSeekMoE to mitigate the performance degradation induced by the effort to ensure load balance.
Figure 2 illustrates the basic architecture of DeepSeek-V3, and we will briefly review the details of MLA and DeepSeekMoE in this section.

#### 2.1.1 Multi-Head Latent Attention

For attention, DeepSeek-V3 adopts the MLA architecture.
Let dd denote the embedding dimension, nhn_{h} denote the number of attention heads, dhd_{h} denote the dimension per head, and 𝐡t∈ℝd\mathbf{h}_{t}\in\mathbb{R}^{d} denote the attention input for the tt-th token at a given attention layer.
The core of MLA is the low-rank joint compression for attention keys and values to reduce Key-Value (KV) cache during inference:

𝐜tK​V\displaystyle\boxed{\color[rgb]{0,0,1}\mathbf{c}_{t}^{KV}}
=WD​K​V​𝐡t,\displaystyle=W^{DKV}\mathbf{h}_{t},

(1)

[𝐤t,1C;𝐤t,2C;…;𝐤t,nhC]=𝐤tC\displaystyle[\mathbf{k}_{t,1}^{C};\mathbf{k}_{t,2}^{C};...;\mathbf{k}_{t,n_{h}}^{C}]=\mathbf{k}_{t}^{C}
=WU​K​𝐜tK​V,\displaystyle=W^{UK}\mathbf{c}_{t}^{KV},

(2)

𝐤tR\displaystyle\boxed{\color[rgb]{0,0,1}\mathbf{k}_{t}^{R}}
=RoPE⁡(WK​R​𝐡t),\displaystyle=\operatorname{RoPE}({W^{KR}}\mathbf{h}_{t}),

(3)

𝐤t,i\displaystyle\mathbf{k}_{t,i}
=[𝐤t,iC;𝐤tR],\displaystyle=[\mathbf{k}_{t,i}^{C};\mathbf{k}_{t}^{R}],

(4)

[𝐯t,1C;𝐯t,2C;…;𝐯t,nhC]=𝐯tC\displaystyle[\mathbf{v}_{t,1}^{C};\mathbf{v}_{t,2}^{C};...;\mathbf{v}_{t,n_{h}}^{C}]=\mathbf{v}_{t}^{C}
=WU​V​𝐜tK​V,\displaystyle=W^{UV}\mathbf{c}_{t}^{KV},

(5)

where 𝐜tK​V∈ℝdc\mathbf{c}_{t}^{KV}\in\mathbb{R}^{d_{c}} is the compressed latent vector for keys and values;
dc(≪dh​nh)d_{c}(\ll d_{h}n_{h}) indicates the KV compression dimension;
WD​K​V∈ℝdc×dW^{DKV}\in\mathbb{R}^{d_{c}\times d} denotes the down-projection matrix;
WU​K,WU​V∈ℝdh​nh×dcW^{UK},W^{UV}\in\mathbb{R}^{d_{h}n_{h}\times d_{c}} are the up-projection matrices for keys and values, respectively;
WK​R∈ℝdhR×dW^{KR}\in\mathbb{R}^{d_{h}^{R}\times d} is the matrix used to produce the decoupled key that carries Rotary Positional Embedding (RoPE) (Su et al., 2024);
RoPE⁡(⋅)\operatorname{RoPE}(\cdot) denotes the operation that applies RoPE matrices;
and [⋅;⋅][\cdot;\cdot] denotes concatenation.
Note that for MLA, only the blue-boxed vectors (i.e., 𝐜tK​V\color[rgb]{0,0,1}\mathbf{c}_{t}^{KV} and 𝐤tR\color[rgb]{0,0,1}\mathbf{k}_{t}^{R}) need to be cached during generation, which results in significantly reduced KV cache while maintaining performance comparable to standard Multi-Head Attention (MHA) (Vaswani et al., 2017).

For the attention queries, we also perform a low-rank compression, which can reduce the activation memory during training:

𝐜tQ\displaystyle\mathbf{c}_{t}^{Q}
=WD​Q​𝐡t,\displaystyle=W^{DQ}\mathbf{h}_{t},

(6)

[𝐪t,1C;𝐪t,2C;…;𝐪t,nhC]=𝐪tC\displaystyle[\mathbf{q}_{t,1}^{C};\mathbf{q}_{t,2}^{C};...;\mathbf{q}_{t,n_{h}}^{C}]=\mathbf{q}_{t}^{C}
=WU​Q​𝐜tQ,\displaystyle=W^{UQ}\mathbf{c}_{t}^{Q},

(7)

[𝐪t,1R;𝐪t,2R;…;𝐪t,nhR]=𝐪tR\displaystyle[\mathbf{q}_{t,1}^{R};\mathbf{q}_{t,2}^{R};...;\mathbf{q}_{t,n_{h}}^{R}]=\mathbf{q}_{t}^{R}
=RoPE⁡(WQ​R​𝐜tQ),\displaystyle=\operatorname{RoPE}({W^{QR}}\mathbf{c}_{t}^{Q}),

(8)

𝐪t,i\displaystyle\mathbf{q}_{t,i}
=[𝐪t,iC;𝐪t,iR],\displaystyle=[\mathbf{q}_{t,i}^{C};\mathbf{q}_{t,i}^{R}],

(9)

where 𝐜tQ∈ℝdc′\mathbf{c}_{t}^{Q}\in\mathbb{R}^{d_{c}^{\prime}} is the compressed latent vector for queries;
dc′(≪dh​nh)d_{c}^{\prime}(\ll d_{h}n_{h}) denotes the query compression dimension;
WD​Q∈ℝdc′×d,WU​Q∈ℝdh​nh×dc′W^{DQ}\in\mathbb{R}^{d_{c}^{\prime}\times d},W^{UQ}\in\mathbb{R}^{d_{h}n_{h}\times d_{c}^{\prime}} are the down-projection and up-projection matrices for queries, respectively;
and WQ​R∈ℝdhR​nh×dc′W^{QR}\in\mathbb{R}^{d_{h}^{R}n_{h}\times d_{c}^{\prime}} is the matrix to produce the decoupled queries that carry RoPE.

Ultimately, the attention queries (𝐪t,i\mathbf{q}_{t,i}), keys (𝐤j,i\mathbf{k}_{j,i}), and values (𝐯j,iC\mathbf{v}_{j,i}^{C}) are combined to yield the final attention output 𝐮t\mathbf{u}_{t}:

𝐨t,i\displaystyle\mathbf{o}_{t,i}
=∑j=1tSoftmaxj⁡(𝐪t,iT​𝐤j,idh+dhR)​𝐯j,iC,\displaystyle=\sum_{j=1}^{t}\operatorname{Softmax}_{j}(\frac{\mathbf{q}_{t,i}^{T}\mathbf{k}_{j,i}}{\sqrt{d_{h}+d_{h}^{R}}})\mathbf{v}_{j,i}^{C},

(10)

𝐮t\displaystyle\mathbf{u}_{t}
=WO​[𝐨t,1;𝐨t,2;…;𝐨t,nh],\displaystyle=W^{O}[\mathbf{o}_{t,1};\mathbf{o}_{t,2};...;\mathbf{o}_{t,n_{h}}],

(11)

where WO∈ℝd×dh​nhW^{O}\in\mathbb{R}^{d\times d_{h}n_{h}} denotes the output projection matrix.

#### 2.1.2 DeepSeekMoE with Auxiliary-Loss-Free Load Balancing

Basic Architecture of DeepSeekMoE.

For Feed-Forward Networks (FFNs), DeepSeek-V3 employs the DeepSeekMoE architecture (Dai et al., 2024).
Compared with traditional MoE architectures like GShard (Lepikhin et al., 2021), DeepSeekMoE uses finer-grained experts and isolates some experts as shared ones.
Let 𝐮t\mathbf{u}_{t} denote the FFN input of the tt-th token, we compute the FFN output 𝐡t′\mathbf{h}_{t}^{\prime} as follows:

𝐡t′\displaystyle\mathbf{h}_{t}^{\prime}
=𝐮t+∑i=1NsFFNi(s)⁡(𝐮t)+∑i=1Nrgi,t​FFNi(r)⁡(𝐮t),\displaystyle=\mathbf{u}_{t}+\sum_{i=1}^{N_{s}}{\operatorname{FFN}^{(s)}_{i}\left(\mathbf{u}_{t}\right)}+\sum_{i=1}^{N_{r}}{g_{i,t}\operatorname{FFN}^{(r)}_{i}\left(\mathbf{u}_{t}\right)},

(12)

gi,t\displaystyle g_{i,t}
=gi,t′∑j=1Nrgj,t′,\displaystyle=\frac{g^{\prime}_{i,t}}{\sum_{j=1}^{N_{r}}g^{\prime}_{j,t}},

(13)

gi,t′\displaystyle g^{\prime}_{i,t}
={si,t,si,t∈Topk⁡({sj,t|1⩽j⩽Nr},Kr),0,otherwise,\displaystyle=\begin{cases}s_{i,t},&s_{i,t}\in\operatorname{Topk}(\{s_{j,t}|1\leqslant j\leqslant N_{r}\},K_{r}),\\
0,&\text{otherwise},\end{cases}

(14)

si,t\displaystyle s_{i,t}
=Sigmoid⁡(𝐮tT​𝐞i),\displaystyle=\operatorname{Sigmoid}\left({\mathbf{u}_{t}}^{T}\mathbf{e}_{i}\right),

(15)

where NsN_{s} and NrN_{r} denote the numbers of shared experts and routed experts, respectively;
FFNi(s)⁡(⋅)\operatorname{FFN}^{(s)}_{i}(\cdot) and FFNi(r)⁡(⋅)\operatorname{FFN}^{(r)}_{i}(\cdot) denote the ii-th shared expert and the ii-th routed expert, respectively;
KrK_{r} denotes the number of activated routed experts;
gi,tg_{i,t} is the gating value for the ii-th expert;
si,ts_{i,t} is the token-to-expert affinity;
𝐞i\mathbf{e}_{i} is the centroid vector of the ii-th routed expert;
and Topk⁡(⋅,K)\operatorname{Topk}(\cdot,K) denotes the set comprising KK highest scores among the affinity scores calculated for the tt-th token and all routed experts.
Slightly different from DeepSeek-V2, DeepSeek-V3 uses the sigmoid function to compute the affinity scores, and applies a normalization among all selected affinity scores to produce the gating values.

Auxiliary-Loss-Free Load Balancing.

For MoE models, an unbalanced expert load will lead to routing collapse (Shazeer et al., 2017) and diminish computational efficiency in scenarios with expert parallelism.
Conventional solutions usually rely on the auxiliary loss (Fedus et al., 2021; Lepikhin et al., 2021) to avoid unbalanced load.
However, too large an auxiliary loss will impair the model performance (Wang et al., 2024a).
To achieve a better trade-off between load balance and model performance, we pioneer an auxiliary-loss-free load balancing strategy (Wang et al., 2024a) to ensure load balance.
To be specific, we introduce a bias term bib_{i} for each expert and add it to the corresponding affinity scores si,ts_{i,t} to determine the top-K routing:

gi,t′\displaystyle g^{\prime}_{i,t}
={si,t,si,t+bi∈Topk⁡({sj,t+bj|1⩽j⩽Nr},Kr),0,otherwise.\displaystyle=\begin{cases}s_{i,t},&s_{i,t}+b_{i}\in\operatorname{Topk}(\{s_{j,t}+b_{j}|1\leqslant j\leqslant N_{r}\},K_{r}),\\
0,&\text{otherwise}.\end{cases}

(16)

Note that the bias term is only used for routing.
The gating value, which will be multiplied with the FFN output, is still derived from the original affinity score si,ts_{i,t}.
During training, we keep monitoring the expert load on the whole batch of each training step.
At the end of each step, we will decrease the bias term by γ\gamma if its corresponding expert is overloaded, and increase it by γ\gamma if its corresponding expert is underloaded, where γ\gamma is a hyper-parameter called bias update speed.
Through the dynamic adjustment, DeepSeek-V3 keeps balanced expert load during training, and achieves better performance than models that encourage load balance through pure auxiliary losses.

Complementary Sequence-Wise Auxiliary Loss.

Although DeepSeek-V3 mainly relies on the auxiliary-loss-free strategy for load balance, to prevent extreme imbalance within any single sequence, we also employ a complementary sequence-wise balance loss:

ℒBal\displaystyle\mathcal{L}_{\mathrm{Bal}}
=α​∑i=1Nrfi​Pi,\displaystyle=\alpha\sum_{i=1}^{N_{r}}{f_{i}P_{i}},

(17)

fi=NrKr​T​∑t=1T𝟙\displaystyle f_{i}=\frac{N_{r}}{K_{r}T}\sum_{t=1}^{T}\mathds{1}
(si,t∈Topk⁡({sj,t|1⩽j⩽Nr},Kr)),\displaystyle\left(s_{i,t}\in\operatorname{Topk}(\{s_{j,t}|1\leqslant j\leqslant N_{r}\},K_{r})\right),

(18)

si,t′\displaystyle s^{\prime}_{i,t}
=si,t∑j=1Nrsj,t,\displaystyle=\frac{s_{i,t}}{\sum_{j=1}^{N_{r}}s_{j,t}},

(19)

Pi\displaystyle P_{i}
=1T​∑t=1Tsi,t′,\displaystyle=\frac{1}{T}\sum_{t=1}^{T}{s^{\prime}_{i,t}},

(20)

where the balance factor α\alpha is a hyper-parameter, which will be assigned an extremely small value for DeepSeek-V3;
𝟙​(⋅)\mathds{1}(\cdot) denotes the indicator function;
and TT denotes the number of tokens in a sequence.
The sequence-wise balance loss encourages the expert load on each sequence to be balanced.

Node-Limited Routing.

Like the device-limited routing used by DeepSeek-V2, DeepSeek-V3 also uses a restricted routing mechanism to limit communication costs during training.
In short, we ensure that each token will be sent to at most MM nodes, which are selected according to the sum of the highest KrM\frac{K_{r}}{M} affinity scores of the experts distributed on each node.
Under this constraint, our MoE training framework can nearly achieve full computation-communication overlap.

No Token-Dropping.

Due to the effective load balancing strategy, DeepSeek-V3 keeps a good load balance during its full training.
Therefore, DeepSeek-V3 does not drop any tokens during training.
In addition, we also implement specific deployment strategies to ensure inference load balance, so DeepSeek-V3 also does not drop tokens during inference.

Figure 3:
Illustration of our Multi-Token Prediction (MTP) implementation.
We keep the complete causal chain for the prediction of each token at each depth.

### 2.2 Multi-Token Prediction

Inspired by Gloeckle et al. (2024), we investigate and set a Multi-Token Prediction (MTP) objective for DeepSeek-V3, which extends the prediction scope to multiple future tokens at each position.
On the one hand, an MTP objective densifies the training signals and may improve data efficiency.
On the other hand, MTP may enable the model to pre-plan its representations for better prediction of future tokens.
Figure 3 illustrates our implementation of MTP.
Different from Gloeckle et al. (2024), which parallelly predicts DD additional tokens using independent output heads, we sequentially predict additional tokens and keep the complete causal chain at each prediction depth.
We introduce the details of our MTP implementation in this section.

MTP Modules.

To be specific, our MTP implementation uses DD sequential modules to predict DD additional tokens.
The kk-th MTP module consists of a shared embedding layer Emb⁡(⋅)\operatorname{Emb}(\cdot), a shared output head OutHead⁡(⋅)\operatorname{OutHead}(\cdot), a Transformer block TRMk⁡(⋅)\operatorname{TRM}_{k}(\cdot), and a projection matrix Mk∈ℝd×2​dM_{k}\in\mathbb{R}^{d\times 2d}.
For the ii-th input token tit_{i}, at the kk-th prediction depth, we first combine the representation of the ii-th token at the (k−1)(k-1)-th depth 𝐡ik−1∈ℝd\mathbf{h}_{i}^{k-1}\in\mathbb{R}^{d} and the embedding of the (i+k)(i+k)-th token E​m​b​(ti+k)∈ℝdEmb(t_{i+k})\in\mathbb{R}^{d} with the linear projection:

𝐡i′k=Mk​[RMSNorm⁡(𝐡ik−1);RMSNorm⁡(Emb⁡(ti+k))],\mathbf{h}_{i}^{\prime k}=M_{k}[\operatorname{RMSNorm}(\mathbf{h}_{i}^{k-1});\operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k}))],

(21)

where [⋅;⋅][\cdot;\cdot] denotes concatenation.
Especially, when k=1k=1, 𝐡ik−1\mathbf{h}_{i}^{k-1} refers to the representation given by the main model.
Note that for each MTP module, its embedding layer is shared with the main model.
The combined 𝐡i′k\mathbf{h}_{i}^{\prime k} serves as the input of the Transformer block at the kk-th depth to produce the output representation at the current depth 𝐡ik\mathbf{h}_{i}^{k}:

𝐡1:T−kk=TRMk(𝐡1:T−k′k),\mathbf{h}_{1:T-k}^{k}=\operatorname{TRM}_{k}(\mathbf{h}_{1:T-k}^{\prime k}),

(22)

where TT represents the input sequence length and i:j denotes the slicing operation (inclusive of both the left and right boundaries).
Finally, taking 𝐡ik\mathbf{h}_{i}^{k} as the input, the shared output head will compute the probability distribution for the kk-th additional prediction token Pi+1+kk∈ℝVP_{i+1+k}^{k}\in\mathbb{R}^{V}, where VV is the vocabulary size:

Pi+k+1k=OutHead⁡(𝐡ik).P_{i+k+1}^{k}=\operatorname{OutHead}(\mathbf{h}_{i}^{k}).

(23)

The output head OutHead⁡(⋅)\operatorname{OutHead}(\cdot) linearly maps the representation to logits and subsequently applies the Softmax⁡(⋅)\operatorname{Softmax}(\cdot) function to compute the prediction probabilities of the kk-th additional token.
Also, for each MTP module, its output head is shared with the main model.
Our principle of maintaining the causal chain of predictions is similar to that of EAGLE (Li et al., 2024b), but its primary objective is speculative decoding (Xia et al., 2023; Leviathan et al., 2023), whereas we utilize MTP to improve training.

MTP Training Objective.

For each prediction depth, we compute a cross-entropy loss ℒMTPk\mathcal{L}_{\text{MTP}}^{k}:

ℒMTPk=CrossEntropy(P2+k:T+1k,t2+k:T+1)=−1T∑i=2+kT+1logPik[ti],\mathcal{L}_{\text{MTP}}^{k}=\operatorname{CrossEntropy}(P_{2+k:T+1}^{k},t_{2+k:T+1})=-\frac{1}{T}\sum_{i=2+k}^{T+1}\log P_{i}^{k}[t_{i}],

(24)

where TT denotes the input sequence length, tit_{i} denotes the ground-truth token at the ii-th position, and Pik​[ti]P_{i}^{k}[t_{i}] denotes the corresponding prediction probability of tit_{i}, given by the kk-th MTP module.
Finally, we compute the average of the MTP losses across all depths and multiply it by a weighting factor λ\lambda to obtain the overall MTP loss ℒMTP\mathcal{L}_{\text{MTP}}, which serves as an additional training objective for DeepSeek-V3:

ℒMTP=λD​∑k=1DℒMTPk.\mathcal{L}_{\text{MTP}}=\frac{\lambda}{D}\sum_{k=1}^{D}\mathcal{L}_{\text{MTP}}^{k}.

(25)

MTP in Inference.

Our MTP strategy mainly aims to improve the performance of the main model, so during inference, we can directly discard the MTP modules and the main model can function independently and normally.
Additionally, we can also repurpose these MTP modules for speculative decoding to further improve the generation latency.

## 3 Infrastructures

### 3.1 Compute Clusters

DeepSeek-V3 is trained on a cluster equipped with 2048 NVIDIA H800 GPUs.
Each node in the H800 cluster contains 8 GPUs connected by NVLink and NVSwitch within nodes.
Across different nodes, InfiniBand (IB) interconnects are utilized to facilitate communications.

### 3.2 Training Framework

The training of DeepSeek-V3 is supported by the HAI-LLM framework, an efficient and lightweight training framework crafted by our engineers from the ground up.
On the whole, DeepSeek-V3 applies 16-way Pipeline Parallelism (PP) (Qi et al., 2023a), 64-way Expert Parallelism (EP) (Lepikhin et al., 2021) spanning 8 nodes, and ZeRO-1 Data Parallelism (DP) (Rajbhandari et al., 2020).

In order to facilitate efficient training of DeepSeek-V3, we implement meticulous engineering optimizations.
Firstly, we design the DualPipe algorithm for efficient pipeline parallelism.
Compared with existing PP methods, DualPipe has fewer pipeline bubbles.
More importantly, it overlaps the computation and communication phases across forward and backward processes, thereby addressing the challenge of heavy communication overhead introduced by cross-node expert parallelism.
Secondly, we develop efficient cross-node all-to-all communication kernels to fully utilize IB and NVLink bandwidths and conserve Streaming Multiprocessors (SMs) dedicated to communication.
Finally, we meticulously optimize the memory footprint during training, thereby enabling us to train DeepSeek-V3 without using costly Tensor Parallelism (TP).

#### 3.2.1 DualPipe and Computation-Communication Overlap

Figure 4:
Overlapping strategy for a pair of individual forward and backward chunks (the boundaries of the transformer blocks are not aligned).
Orange denotes forward, green denotes "backward for input", blue denotes "backward for weights", purple denotes PP communication, and red denotes barriers.
Both all-to-all and PP communication can be fully hidden.

For DeepSeek-V3, the communication overhead introduced by cross-node expert parallelism results in an inefficient computation-to-communication ratio of approximately 1:1.
To tackle this challenge, we design an innovative pipeline parallelism algorithm called DualPipe, which not only accelerates model training by effectively overlapping forward and backward computation-communication phases, but also reduces the pipeline bubbles.

The key idea of DualPipe is to overlap the computation and communication within a pair of individual forward and backward chunks.
To be specific, we divide each chunk into four components: attention, all-to-all dispatch, MLP, and all-to-all combine.
Specially, for a backward chunk, both attention and MLP are further split into two parts, backward for input and backward for weights, like in ZeroBubble (Qi et al., 2023b).
In addition, we have a PP communication component.
As illustrated in Figure 4, for a pair of forward and backward chunks, we rearrange these components and manually adjust the ratio of GPU SMs dedicated to communication versus computation.
In this overlapping strategy, we can ensure that both all-to-all and PP communication can be fully hidden during execution.
Given the efficient overlapping strategy, the full DualPipe scheduling is illustrated in Figure 5.
It employs a bidirectional pipeline scheduling, which feeds micro-batches from both ends of the pipeline simultaneously and a significant portion of communications can be fully overlapped.
This overlap also ensures that, as the model further scales up, as long as we maintain a constant computation-to-communication ratio, we can still employ fine-grained experts across nodes while achieving a near-zero all-to-all communication overhead.

Figure 5:
Example DualPipe scheduling for 8 PP ranks and 20 micro-batches in two directions.
The micro-batches in the reverse direction are symmetric to those in the forward direction, so we omit their batch ID for illustration simplicity.
Two cells enclosed by a shared black border have mutually overlapped computation and communication.

In addition, even in more general scenarios without a heavy communication burden, DualPipe still exhibits efficiency advantages.
In Table 2, we summarize the pipeline bubbles and memory usage across different PP methods.
As shown in the table, compared with ZB1P (Qi et al., 2023b) and 1F1B (Harlap et al., 2018), DualPipe significantly reduces the pipeline bubbles while only increasing the peak activation memory by 1P​P\frac{1}{PP} times.
Although DualPipe requires keeping two copies of the model parameters, this does not significantly increase the memory consumption since we use a large EP size during training.
Compared with Chimera (Li and Hoefler, 2021), DualPipe only requires that the pipeline stages and micro-batches be divisible by 2, without requiring micro-batches to be divisible by pipeline stages.
In addition, for DualPipe, neither the bubbles nor activation memory will increase as the number of micro-batches grows.

Method
Bubble
Parameter
Activation

1F1B
(P​P−1)​(F+B)(PP-1)(F+B)
1×1\times
P​PPP

ZB1P
(P​P−1)​(F+B−2​W)(PP-1)(F+B-2W)
1×1\times
P​PPP

DualPipe (Ours)
(P​P2−1)​(F&B+B−3​W)(\frac{PP}{2}-1)(F\&B+B-3W)
2×2\times
P​P+1PP+1

Table 2:
Comparison of pipeline bubbles and memory usage across different pipeline parallel methods. FF denotes the execution time of a forward chunk, BB denotes the execution time of a full backward chunk, WW denotes the execution time of a "backward for weights" chunk, and F&BF\&B denotes the execution time of two mutually overlapped forward and backward chunks.

#### 3.2.2 Efficient Implementation of Cross-Node All-to-All Communication

In order to ensure sufficient computational performance for DualPipe, we customize efficient cross-node all-to-all communication kernels (including dispatching and combining) to conserve the number of SMs dedicated to communication.
The implementation of the kernels is co-designed with the MoE gating algorithm and the network topology of our cluster.
To be specific, in our cluster, cross-node GPUs are fully interconnected with IB, and intra-node communications are handled via NVLink.
NVLink offers a bandwidth of 160 GB/s, roughly 3.2 times that of IB (50 GB/s).
To effectively leverage the different bandwidths of IB and NVLink, we limit each token to be dispatched to at most 4 nodes, thereby reducing IB traffic.
For each token, when its routing decision is made, it will first be transmitted via IB to the GPUs with the same in-node index on its target nodes.
Once it reaches the target nodes, we will endeavor to ensure that it is instantaneously forwarded via NVLink to specific GPUs that host their target experts, without being blocked by subsequently arriving tokens.
In this way, communications via IB and NVLink are fully overlapped, and each token can efficiently select an average of 3.2 experts per node without incurring additional overhead from NVLink.
This implies that, although DeepSeek-V3 selects only 8 routed experts in practice, it can scale up this number to a maximum of 13 experts (4 nodes ×\times 3.2 experts/node) while preserving the same communication cost.

[Truncated for concise benchmark corpus]

