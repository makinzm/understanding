# Meta Information

- URL: [Not Every Token Deserves Softmax](https://arxiv.org/abs/2612.06276)
- LICENSE: [arXiv.org - Non-exclusive license to distribute](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html) (the paper itself is reported as CC BY 4.0)
- Reference: Bick, A., Afzal, A., Waleffe, R., Lahoti, A., Patwary, M., Shoeybi, M., Catanzaro, B., Xing, E. P., & Gu, A. (2026). Not Every Token Deserves Softmax. arXiv:2612.06276 (cs.LG).
- Code: https://github.com/goombalab/ark

> [!NOTE]
> This summary was built from the arXiv HTML rendering; the appendices (training recipe, evaluation protocol, implementation algorithms) and the reference list were not available. Items missing from the main text (learning rate, optimizer, batch size, $\tau$, $\lambda_{\mathrm{approx}}$, $\lambda_{\max}$, $\eta$, chunk size $C$, head counts) are not stated here.

# Overview

Softmax attention caches every token's key and value, so memory grows linearly with the sequence length $T$. Linear attention compresses the past into a fixed-size state, but its recall is limited. Existing hybrids (e.g., GLA/GDN layers interleaved with attention layers at 1:4 or 1:6) choose the kernel per *layer*. **Attention Routing Kernels (Ark)** chooses it per *token*, in every layer and every KV group:

- A learned router sends each token to exactly one of two memories: a KV cache (exponential kernel) or a fixed-size recurrent state (linear kernel).
- Every query reads both memories under one shared normalizer.
- Reported claims: at 400M–2B parameters Ark is competitive with Transformers and hybrids, with ~90% less memory than Transformers and 25–53% less than hybrids. At 64K context the 2B model decodes 1.8× faster than a GLA hybrid and 3.8× faster than FlashAttention-4.

**Applicability**: practitioners who pre-train (from scratch) long-context LMs and care about decode-time memory and latency, e.g., serving many concurrent long requests on one GPU. It is not a drop-in change for a pre-trained Transformer, because the backbone is trained with the routing in the forward pass.

# Background

## Input / Output

- Input: $X \in \mathbb{R}^{T \times d}$; queries $Q, K \in \mathbb{R}^{T \times d_k}$, values $V \in \mathbb{R}^{T \times d_v}$.
- Output: $o_t \in \mathbb{R}^{d_v}$ for each position $t$.
- $h$ query heads share $h_{kv} \le h$ KV groups (grouped-query layout); each KV group's $h/h_{kv}$ query heads read the same keys and values.

## Causal attention with a general kernel

```math
\begin{align}
  o_t = \frac{\sum_{j \le t} \mathrm{sim}(q_t, k_j)\, v_j}{\sum_{j \le t} \mathrm{sim}(q_t, k_j)}
\end{align}
```

| Kernel | $\mathrm{sim}(q_t,k_j)$ | Memory per KV group | Work |
|---|---|---|---|
| Softmax (exponential) | $\exp(q_t^\top k_j)$ ($1/\sqrt{d_k}$ folded into $q$) | $O(T_k(d_k+d_v))$ (grows) | $O(T_q T_k (d_k+d_v))$ |
| Linear | $\phi(q_t)^\top \phi(k_j)$, $\phi \ge 0$ | $O(d_k d_v + d_k)$ (fixed) | $O(T[C(d_k+d_v)+d_k d_v])$ (chunkwise, chunk size $C$) |

The linear form uses states $S_t = \sum_{j \le t}\phi(k_j)v_j^\top \in \mathbb{R}^{d_k \times d_v}$ and $z_t = \sum_{j\le t}\phi(k_j) \in \mathbb{R}^{d_k}$, giving $o_t = S_t^\top\phi(q_t) / \phi(q_t)^\top z_t$.

## Temporal decay

With scalar, data-dependent forget gates $f_u \in (0,1]$ and $f_{j:t} = \prod_{u=j+1}^{t} f_u$ ($f_{t:t}=1$), each term is weighted by $f_{j:t}$. The linear recurrence becomes $S_t = f_t S_{t-1} + \phi(k_t)v_t^\top$, $z_t = f_t z_{t-1} + \phi(k_t)$.

# Attention Routing Kernels

## Token-level routing

A router $r(x_j) \in \{0,1\}$ assigns each token one kernel: $1$ = exponential (store key/value in the KV cache), $0$ = linear (fold into the recurrent state). Retained set: $R(t) = \{j \le t : r(x_j) = 1\}$. Routing depends only on $x_j$, so it is causal.

```math
\begin{align}
  o_t &= \frac{S_t^\top\phi(q_t) + \sum_{j\in R(t)} \exp(q_t^\top k_j)\, f_{j:t}\, v_j}{\phi(q_t)^\top z_t + \sum_{j\in R(t)} \exp(q_t^\top k_j)\, f_{j:t}} \\
  S_t &= f_t S_{t-1} + (1 - r(x_t))\,\phi(k_t) v_t^\top \\
  z_t &= f_t z_{t-1} + (1 - r(x_t))\,\phi(k_t)
\end{align}
```

Both branches share the decay and a single normalizer, so the two memories compete for attention mass in one softmax-like distribution rather than being averaged independently.

## Router and its training

Per layer $\ell$ and KV group $g$, with $W_R^{(\ell,g)} \in \mathbb{R}^{1\times d}$ and threshold $\tau \in (0,1)$:

```math
\begin{align}
  \tilde r_{\ell g}(x_t) &= \sigma(W_R^{(\ell,g)} x_t) \in (0,1) \\
  r_{\ell g}(x_t) &= \mathbf{1}[\tilde r_{\ell g}(x_t) > \tau]
\end{align}
```

The router is trained with a distillation-style objective against the softmax "teacher" $P^{\exp}_{tj}$ (normalized over $u \le t$), using $P^{\mathrm{lin}}_{tj}$ as the linear-kernel distribution:

```math
\begin{align}
  \widetilde P_{tj} &= \frac{\tilde r_j P^{\exp}_{tj} + (1-\tilde r_j) P^{\mathrm{lin}}_{tj}}{\sum_{u \le t}\left[\tilde r_u P^{\exp}_{tu} + (1-\tilde r_u) P^{\mathrm{lin}}_{tu}\right]} \\
  \mathcal{L}_{\mathrm{approx}} &= \frac{1}{|\mathcal{Q}|}\sum_{t\in\mathcal{Q}} \mathrm{KL}\!\left(P^{\exp}_t \,\|\, \widetilde P_t\right) \\
  \bar c_{\mathrm{lin},b} &= \frac{1}{|\mathcal{U}_b|}\sum_{(\ell,g,t)\in\mathcal{U}_b} \mathbf{1}[\tilde r_{\ell g}(x_{bt}) \le \tau] \\
  \mathcal{L}_{\mathrm{budget}} &= \frac{1}{B}\sum_{b=1}^{B} \max\!\left(c^*_{\mathrm{lin}} - \bar c_{\mathrm{lin},b},\, 0\right)^2 \\
  \mathcal{L}_{\mathrm{router}} &= \lambda_{\mathrm{approx}}\mathcal{L}_{\mathrm{approx}} + \lambda_{\mathrm{budget}}\mathcal{L}_{\mathrm{budget}}
\end{align}
```

- $\mathcal{Q}$: query positions sampled uniformly with replacement ($|\mathcal{Q}|=10$ per sequence; an unbiased estimate of the full average, and one sample is enough to avoid router collapse per the ablation).
- $\mathcal{U}_b$: all $(\ell, g, t)$ entries of sequence $b$ — pooling across layers and groups lets the router decide *where* to spend its KV budget.
- $c^*_{\mathrm{lin}}$: target linear fraction (0.9, i.e., 10% KV retention). The budget loss only penalizes being *below* the target.
- $\lambda_{\mathrm{budget}}$ is adapted: $\lambda_{\mathrm{budget}} \leftarrow \mathrm{clip}(\lambda_{\mathrm{budget}} + \eta\,\mathrm{EMA}[c^*_{\mathrm{lin}} - \bar c_{\mathrm{lin}}], 0, \lambda_{\max})$.
- Gradients flow through $1-\tilde r$ with a straight-through estimator.
- **Gradient isolation**: router losses update only the router (inputs detached); the backbone is trained only by the LM loss. The router gets no LM gradient because the forward pass uses hard decisions.

> [!IMPORTANT]
> Intuition: the router learns which tokens the softmax teacher actually needs exact access to (e.g., needle-like facts), and sends the rest to the lossy compressed state.

## Block design

Each layer = Ark mixer + gated MLP. Mixer steps:
1. Project input to values $v$, router scores $\tilde r_t$, decay gates $f_t$, and per-branch queries/keys.
2. Route each (token, KV group) entry.
3. Read both memories under the shared normalizer.
4. RMSNorm, swish output gate, output projection.

Details: the linear branch adds low-rank (LoRA) adapters to the Q/K projections (branch-specific adapters); each branch has its own QK-RMSNorm; no short convolutions; default feature map $\phi(x) = 1 + \mathrm{elu}(x)$.

# Efficient Computation

Once routing is fixed the two branches run independently and are merged exactly (no approximation introduced by splitting).

## Algorithm (calculation order)

```text
Prefill / training, per layer and KV group:
 1. Compute r_t for all t  (router hard decision).
 2. Exponential branch:
      prefix-scan the mask -> pack retained K, V into a contiguous buffer
      store original positions p_j, causal frontiers, retained count,
      cumulative log-forget L(t) = sum_{u<=t} log f_u
      attention logits get offset L(t) - L(p_j) = log f_{p_j:t}
      skip future tiles; mask only boundary tiles; online softmax in FP32
      -> o_exp_t, log Z_exp_t
 3. Linear branch (full timeline, retained keys masked: phi~(k_j) = (1 - r_j) phi(k_j)):
      a. local chunk: A_tj = logsumexp_d(log phi(q_t)_d + log phi~(k_j)_d) + Delta_{j->t}
         (parallel over chunks), plus a per-chunk summary (mean V, log-mass)
      b. state scan: sequential across chunks, parallel over state entries
         log z_prev = log z_acc(c-1) + Delta;  log z_acc(c) = logaddexp(log z_prev, log z_loc)
      c. query readout: combine boundary state with local keys; normalize by exp(. - log Z_t)
      -> o_lin_t, log Z_lin_t
 4. Merge: (w_lin, w_exp) = softmax(log Z_lin_t, log Z_exp_t)
           o_t = w_lin * o_lin_t + w_exp * o_exp_t
```

The log-space formulation (storing normalized mean $\bar V_d = S_d/z_d$ and log-mass $\log z_d$) avoids overflow. A branch with no keys has log-mass $-\infty$ and weight 0.

## Decoding

For each new token: if $r_t = 0$, update the recurrent state; if $r_t = 1$, append key, value, position, and $L(t)$ to the KV cache, and the recurrent state only decays ($\log z_{t,d} = \log z_{t-1,d} + \log f_t$, mean unchanged — so the decode kernel writes just $d_k$ log-masses, skipping the $d_k\times d_v$ mean store). Every query reads both memories.

## Cost

- Prefill/training: $O(T d_k d_v + T C (d_k+d_v) + T\,|R(T)|\,(d_k+d_v))$; the quadratic term scales with $T|R(T)|$ rather than $T^2$ (~1/10 of full attention's pairwise work at 10% retention).
- Decode memory per request/layer/KV group: $O(d_k d_v + d_k + (d_k+d_v)\sum_{i \le P+j} r_i)$ for prompt length $P$.
- With retention $\rho=0.1$ and $d_k=d_v=128$, Ark needs fewer logical memory accesses than full attention once the average context exceeds ≈136 tokens.

# Differences from Related Methods

| Method | Granularity of kernel choice | Memory behaviour |
|---|---|---|
| Transformer (softmax) | none (all exponential) | KV grows linearly with $T$ |
| Linear attention / GLA / GDN | none (all linear) | fixed state, limited recall |
| Hybrids (attention:recurrent 1:4, 1:6) | per layer | a few layers keep a full KV cache |
| Inference-time KV eviction | per token, *training-free*, heuristic | dropped tokens are lost entirely |
| **Ark** | per token, per layer, per KV group, *learned* | ~10% tokens in KV cache; the rest are compressed (not discarded) in the state |

Key distinction from eviction: tokens routed to the linear branch are still summarized in the recurrent state, and the model is trained end-to-end with routing in the loop.

# Experiments

- Dataset (training): SlimPajama, from scratch.
- Model sizes: ~400M (24 layers, 15B tokens; Ark 374M), ~800M (24 layers, 32B tokens; Ark 770M), ~2B (28 layers, 200B tokens; Ark 2275M). 400M/800M recipe follows Yang et al. (2024b).
- Ark settings: target KV retention 10%, $|\mathcal{Q}|=10$, $d_k=d_v=128$ at 2B, same grouped-query layout as the Transformer baseline.
- Baselines: Transformer; hybrids with 1:4 and 1:6 attention-to-recurrent ratios (GLA, GDN).
- Evaluation: recall and long-context (RULER, BABILong, NIAH variants, SWDE, FDA, SQuAD, HotpotQA, TriviaQA, DROP, Natural Questions); language modeling / commonsense (LAMBADA, PIQA, HellaSwag, WinoGrande, ARC-e, ARC-c).
- Hardware: Triton kernels; throughput in BF16 on one H100.
- Key results:
  - 2B: Ark averages 53.4 on commonsense tasks vs 54.4 for GDN 1:4, with 45% fewer stored elements.
  - At equal memory, Ark beats the best training-free eviction policy on nearly all tasks (800M FDA: 81.3 vs 41.9).
  - One sampled query per sequence suffices to avoid router collapse.
  - At a matched ~10% KV budget, learned routing beats periodic and random allocation, especially on the UUID needle task (70–75% vs <7%).
  - Efficiency: ~90% less memory than Transformers, 25–53% less than hybrids; 1.8× faster than a GLA hybrid and 3.8× faster than FlashAttention-4 at 64K decoding (2B).
- Ablations: feature maps, QK adapters/normalization, positional encoding, number of sampled queries, learned vs. random routing. A further analysis (forced routing, answer-token rerouting) examines how the two memories are used.
