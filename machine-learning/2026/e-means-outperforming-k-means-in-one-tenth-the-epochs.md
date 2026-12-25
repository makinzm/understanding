# Meta Information

- URL: [e-means: outperforming k-means (in one-tenth the epochs)](https://arxiv.org/abs/2611.09501)
- LICENSE: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (as listed on the arXiv abstract page; the arXiv default is [Non-exclusive license to distribute](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html))
- Reference: Bessa, S., Mazaré, P.-E., Szilvasy, G., Cabannes, L., Touvron, H., Picard, D., Douze, M., & Jégou, H. (2026). e-means: outperforming k-means (in one-tenth the epochs). arXiv:2611.09501.

> [!CAUTION]
> This summary was written from the abstract page and the first ~100k characters of the HTML version (about 40% of the text was not read: later experiments, appendices A-O, references). Exact formulas and constants not listed below should be checked against the paper. Formula forms here are reconstructions from the textual description.

# Overview

e-means is a mini-batch k-means variant. It replaces the classic per-cluster running-average update with an exponential moving average (EMA) of per-cluster counts and sums, and adds deep-learning-style optimization practice: a cosine-annealed step size, dead-cluster revival, and a finalization stage. The authors fit scaling laws that set the batch size and step size from the problem size, so no hyperparameter sweep is needed.

**Who/when/where it applies:** practitioners who cluster large embedding collections (image/text embeddings, 1M to 10B vectors), for example to build IVF indexes for vector search or to build quantization codebooks, and who have a GPU (the paper uses H100 80GB; CPU runs use 2x Xeon Platinum 8462Y+, 64 cores). It is tuned on relatively high-dimensional embeddings. The authors note the scaling laws may transfer less well to data whose intrinsic dimensionality differs.

# Problem Setting (Input / Output)

- Input: dataset $X = \{x_i\}_{i=1}^{n}$, $x_i \in \mathbb{R}^{d}$; number of clusters $k$; budget $T$ (number of epochs / iterations).
- Output: centroids $C \in \mathbb{R}^{k \times d}$ minimizing the mean squared error (MSE) $\frac{1}{n}\sum_i \min_j \lVert x_i - c_j \rVert^2$.
- Per iteration: a batch $B_t \in \mathbb{R}^{b \times d}$ is assigned to nearest centroids (a $b \times k$ distance computation).

# Method

## Baselines

| Method | Update | Cost / behavior |
|---|---|---|
| Lloyd's k-means | Full-batch assignment, then recompute means | One full pass per iteration; the paper uses 25 epochs as the reference quality |
| Mini-batch k-means (MacQueen, Sculley) | Per-cluster running average with $1/\text{count}$ step | Cheap, but plateaus at worse MSE |
| k-means++ | Seeding by distance-proportional sampling | Better init, extra cost; little help to e-means |
| e-means | EMA of counts and sums, cosine step schedule, revival | Reaches Lloyd's 25-epoch MSE in 0.7-1.6 epochs |

## EMA optimization (Sec. 4.1)

Each cluster $j$ keeps a count $N_j$ and a vector sum $S_j \in \mathbb{R}^{d}$. For each batch, let $n_j$ be the number of batch points assigned to $j$ and $s_j$ their sum. With decay $\gamma$ and step $\alpha = 1-\gamma$:

```math
\begin{align}
  N_j &\leftarrow \gamma N_j + \alpha\, n_j \\
  S_j &\leftarrow \gamma S_j + \alpha\, s_j \\
  c_j &= S_j / N_j
\end{align}
```

The step $\alpha$ follows a cosine schedule from a peak $\alpha_0$ down to $0.1\,\alpha_0$. Initialization is random (sampled points).

**Dead-cluster revival:** every $F = 5$ batches, clusters with low usage are re-seeded by splitting high-value donor clusters. This was the most important ablation component (removing it raised test MSE by about 2.6%; other components each changed it by under 1%).

## Pseudocode (calculation order)

```text
init C from random data points; N_j <- 1 (assumed), S_j <- c_j
for t in 1..T_iters:
    alpha <- cosine_schedule(t; alpha_0 -> 0.1*alpha_0);  gamma <- 1 - alpha
    B <- sample batch of size b
    a_i <- argmin_j ||x_i - c_j||^2 for x_i in B       # assignment
    compute n_j, s_j per cluster
    N_j <- gamma*N_j + alpha*n_j ;  S_j <- gamma*S_j + alpha*s_j
    c_j <- S_j / N_j
    if t % F == 0: revive dead clusters by splitting donors
finalize (last-epoch-mean OR slow-EMA)
```

## Finalization (Sec. 4.2)

- *last-epoch-mean*: average of the last epoch's iterates; optimizes training MSE.
- *slow-EMA*: a slower EMA; optimizes out-of-sample MSE.

## Scaling laws (Sec. 4.3)

Power laws (linear in log space) give the peak step $\alpha_0$ and batch size $b$ as functions of $k$, $n$, $T$, fitted on the DEEP dataset. The batch-size law targets the "knee", where validation MSE is 0.2% above its minimum. This replaces hyperparameter sweeps for new datasets.

## Variants

- **e-means-ivf (4.4):** approximate assignment through an inverted-file index, making assignment sublinear in $k$; used for 16M clusters on 10B points.
- **e-means-balanced (4.5):** adds a learnable per-cluster bias to the assignment score so cluster sizes are balanced.

# Differences from related methods

- vs. Sculley mini-batch k-means: fixed-horizon EMA with scheduled step instead of a $1/\text{count}$ step that decays forever; adds revival and finalization.
- vs. EMA codebooks in VQ-VAE / audio codecs: same EMA idea, but here with a tuned schedule, scaling laws, and a standalone clustering goal.
- vs. exact acceleration (Elkan, Yinyang, SuperKMeans, Flash-KMeans, cuML): those speed up Lloyd's exactly or via bounds; e-means changes the optimization algorithm itself.

# Experiments

- Datasets: image and text embedding sets from about 1M to 1B vectors (DEEP used to fit the scaling laws); new **DINO10B** (10 billion DINO embeddings). Exact split sizes not read.
- Hardware: H100 80GB GPUs; 2x Xeon Platinum 8462Y+ (64 cores) for CPU runs.
- Baselines: Lloyd's k-means, k-means++, Faiss, SuperKMeans, Flash-KMeans, cuML.
- Results: e-means matches Lloyd's 25-epoch MSE in 0.7-1.6 epochs, reported as 12-102x GPU wall-clock speedups (13.4x-102.1x versus Flash-KMeans in Table 4). On DINO10B, e-means-ivf builds 16M clusters in 1.5 epochs with loss below Lloyd's at 25 epochs. k-means++ init gave only slight gains at higher cost; training past 25 epochs did not help.
- Code: Faiss `contrib/e_means`; project page e-means.github.io.

# Limitations (stated by authors)

- Scaling laws were fit on high-dimensional data; the intrinsic dimension of new data is hard to know in advance.
- No gain from running beyond 25 epochs in their experiments.
