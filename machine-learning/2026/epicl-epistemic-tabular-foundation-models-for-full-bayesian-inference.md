# Meta Information

- URL: [EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference](https://arxiv.org/abs/2612.04473)
- LICENSE: [arXiv.org - Non-exclusive license to distribute](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)
- Reference: Braun, S., Jordan, M. I., Bach, F., Holzmüller, D. (2026). EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference. arXiv:2612.04473 [stat.ML].
- Code/weights: pre-training code and weights are linked from the abstract page (GitHub `ElSacho/EpICL`).

> [!NOTE]
> This summary is based on the arXiv abstract page and the first ~100K characters of the HTML version (Sections 1-4.2 partially). Appendices B-J, the references, and the tail of §4.2 were not read, so details such as optimizer, learning rate and batch size are not covered.

# Overview

## Problem

Tabular foundation models (TFMs, e.g. TabPFN, TabICL, Kumo Tabular) predict test labels from test inputs and a labeled training set ("context") in a single forward pass, approximating Bayesian inference. However, they output only the *marginal* predictive law of each query label. Consequently:

- They cannot give credible intervals for functionals of the data-generating process (e.g. $E[Y \mid x]$, an average treatment effect, a sum over a group of rows), because that requires the *joint* law of several labels, which are dependent given the context alone (they share an unknown parameter $\psi$).
- They cannot separate epistemic uncertainty (reducible, about $\psi$) from aleatoric uncertainty (irreducible noise).

## Contribution

EpICL (Epistemic In-Context Learning) is presented as the first epistemic TFM. It combines a TFM trunk with a neural-process-style output head:

1. A **warped Student-$t$ process** head that gives an exact joint predictive density over a block of queries.
2. **EpICL-Lat**, an optional latent-variable version (mixture over $K$ processes).
3. **Copula coupling**, which transplants EpICL's dependence structure onto any other TFM's marginals without retraining.
4. A closed-form-ish **epistemic/aleatoric decomposition**.

Applicable to: practitioners with regression problems on tabular data with small to medium context (median 2.5K rows, up to ~19K for exact conditioning) who need joint uncertainty, e.g. batch active learning, causal-effect intervals, uncertainty on totals, Bayes-risk estimation. Regression only (no classification in the main text).

# Method

## Setup and notation

- Context $D_C = (X_C, \mathbf{y}_C)$ with $n$ rows: $X_C \in \mathbb{R}^{n \times d}$, $\mathbf{y}_C \in \mathbb{R}^{n}$.
- Query block $D_T = (X_T, \mathbf{y}_T)$ with $T$ rows: $X_T \in \mathbb{R}^{T \times d}$, $\mathbf{y}_T \in \mathbb{R}^{T}$.
- Output: a joint density $q_\theta(\mathbf{y}_T \mid X_T, D_C)$ over the whole block.

Training minimizes the **joint** negative log-likelihood of a block rather than the per-query marginal loss used by standard TFMs:

```math
\begin{align}
\mathcal{L}_{\mathrm{joint}}(\theta) = \mathbb{E}_{\psi, D}\left[ -\frac{1}{T} \log q_\theta(\mathbf{y}_T \mid X_T, D_C) \right]
\end{align}
```

Its minimizer is the true joint posterior predictive $\mathbb{E}_\psi[\prod_t p(y_t \mid x_t, \psi) \mid D_C]$: queries are independent given $\psi$ but not given $D_C$ alone.

## Warped Student-$t$ process head (§2.1)

For each row (context rows, query rows, and label-free copies of context inputs) the network outputs:

| Output | Shape per row | Meaning |
|---|---|---|
| $m(x)$ | scalar | prior mean |
| $\sigma^2(x) > 0$ | scalar | noise variance |
| $v(x)$ | scalar | kernel amplitude |
| $\varphi(x)$ | $\mathbb{R}^{r}$, $r=32$ | kernel features |
| $w(\cdot \mid x)$ | monotone rational-quadratic spline | warp of the label |

Kernel (RBF on learned features, per-row amplitude; positive semi-definite, non-stationary), with $u = \varphi/\sqrt{r}$:

```math
\begin{align}
k(x, x') = v(x)\, v(x') \exp\left(-\tfrac{1}{2} \| u(x) - u(x') \|^2\right)
\end{align}
```

Calculation order (in the warped latent space, $K_{AB} = [k(x_a, x_b)]$, $\Lambda_A = \mathrm{diag}(\sigma^2(x_a))$):

```math
\begin{align}
\mu_T &= m_T + K_{TC}(K_{CC} + \Lambda_C)^{-1}(\mathbf{y}_C - m_C) \\
\Gamma_T &= K_{TT} - K_{TC}(K_{CC} + \Lambda_C)^{-1} K_{CT} \\
\Sigma_T &= \Gamma_T + \Lambda_T \\
\beta &= (\mathbf{y}_C - m_C)^\top (K_{CC} + \Lambda_C)^{-1} (\mathbf{y}_C - m_C) \\
\kappa &= \frac{\nu + \beta - 2}{\nu + n - 2}
\end{align}
```

The query law is a multivariate Student-$t$ with $\nu + n$ degrees of freedom, mean $\mu_T \in \mathbb{R}^T$ and covariance $\kappa \Sigma_T \in \mathbb{R}^{T \times T}$ (one learned $\nu \ge 3$). Here $w(\mathbf{y})$ denotes labels mapped through the warp (the context labels $\mathbf{y}_C$ above are taken in warped space). The exact label-space density is

```math
\begin{align}
\log p(\mathbf{y}_T \mid X_T, D_C) = \log t_{\nu+n}\big(w(\mathbf{y}_T); \mu_T, \kappa \Sigma_T\big) + \sum_{t} \log w'(y_t \mid x_t)
\end{align}
```

Because the warp is monotone, quantiles and function draws are exact. Conditioning costs one Cholesky factorization of the $n \times n$ matrix $K_{CC} + \Lambda_C$.

## EpICL-Lat (§2.2)

- Draw $z_k \sim \mathcal{N}(0, I_{16})$, $k = 1, \dots, K$ with $K = 32$.
- Add a learned linear map $W z_k$ to every row's token at an intermediate in-context layer, so each draw yields its own process parameters $\theta_k = \theta(D_C, z_k)$.
- The prior over $z$ is fixed; there is no encoder and no ELBO. Weights come from self-normalized importance sampling with the prior as proposal:

```math
\begin{align}
p(\mathbf{y}_T \mid X_T, D_C) &\approx \sum_{k=1}^{K} \omega_k\, p(\mathbf{y}_T \mid X_T, D_C, z_k) \\
\omega_k &= \frac{p(\mathbf{y}_C \mid X_C, z_k)}{\sum_{j} p(\mathbf{y}_C \mid X_C, z_j)}
\end{align}
```

The evidence $p(\mathbf{y}_C \mid X_C, z_k)$ is a Student-$t$ density at the context copies and reuses the Cholesky factor, so it is free. Since the network also sees the labels, $\omega_k$ is a learned score, not an exact posterior. Loss: $-\frac{1}{T}\log \sum_k \omega_k\, p(\mathbf{y}_T \mid X_T, D_C, z_k)$.

## Copula coupling (§2.3)

By Sklar's theorem a joint law = marginals + copula. To give any TFM (target CDF $F_t$) EpICL's dependence structure, sample $\hat{\mathbf{y}}_T$ from EpICL and map:

```math
\begin{align}
y_t = F_t^{-1}\big(F_t^{\mathrm{Ep}}(\hat{y}_t)\big)
\end{align}
```

The joint NLL per query equals the target's marginal NLL minus $\frac{1}{T}\log c$ ($c$ = EpICL's copula density). For EpICL the copula is Student-$t$ with closed-form $c$; for EpICL-Lat $c$ is computed by bisection. Example: **KumoL-Epi** = Kumo Tabular-L marginals + EpICL copula.

## Epistemic / aleatoric decomposition (§2.4)

With $\psi$ the shared unknowns, law of total variance gives

```math
\begin{align}
\sigma_e^2(x_t) = \mathrm{Var}_\psi\big(\mathbb{E}[y_t \mid \psi]\big), \qquad \sigma_a^2(x_t) = \mathbb{E}_\psi\big[\mathrm{Var}(y_t \mid \psi)\big]
\end{align}
```

Each label is written via three standard variables: $r$ (process scale), $\xi_t$ (correlated function term), $\varepsilon_t$ (fresh noise):
$y_t = w^{-1}\big(\mu_t + \sqrt{\kappa r}(\gamma_t \xi_t + \sigma(x_t)\varepsilon_t) \mid x_t\big)$, $\gamma_t = [\Gamma_T]_{tt}^{1/2}$. With the identity warp, $\sigma_e^2 = \kappa [\Gamma_T]_{tt}$ and $\sigma_a^2 = \kappa \sigma^2(x_t)$; with a general warp both are obtained by Gauss-Hermite quadrature over at most 3 dimensions, without sampling.

# Pre-training and Inference (§3)

- **Trunk**: Kumo Tabular (S and L) frozen up to the input of in-context layer $L-2$. Trainable: last two in-context layers, final norm, and an output MLP whose last linear layer is replaced to emit $(m, \sigma^2, v, \varphi, \text{warp})$; warp initialized to identity. EpICL-Lat injects the latent at layer $L-2$ input; the frozen part runs once, the last layers/head/conditioning run once per draw.
- **Numerics**: process linear algebra in float64 with small jitter.
- **Pre-training data**: datasets sampled on the fly from Kumo Tabular's synthetic prior; context size curriculum from 1 to 10K rows; exact joint NLL as loss.

Inference pseudocode:

```text
Input: context (X_C, y_C), queries X_T (block of at most 1K rows)
1. One forward pass over context rows, query rows, and label-free copies of X_C
   -> m, sigma^2, v, phi, warp per row
2. Map y_C through the warp; build K_CC + Lambda_C; one Cholesky (O(n^3))
3. Compute mu_T, Gamma_T, beta, kappa  (queries add O(n^2 T + n T^2))
4. (EpICL-Lat) repeat 2-3 for each of K=32 draws z_k; combine with omega_k
5. Output joint Student-t law over y_T (density, exact quantiles, samples)
6. (KumoL-Epi) run Kumo Tabular-L once, then apply copula coupling
Long test sets are split into independent blocks (queries do not attend to each other).
```

**Large contexts**: replacing the RBF factor with $D$ random Fourier features makes the kernel rank-$D$, giving $O(nD^2 + D^3)$ time and $O(nD)$ memory (e.g. $n=60$K, $D=1024$: ~0.5 GB vs ~29 GB for an exact float64 kernel). Caveat: can underestimate posterior variance far from data.

# Differences from Related Methods

| Method | Output | Joint law over queries | Epistemic/aleatoric split |
|---|---|---|---|
| TabPFN / TabICL / Kumo Tabular | marginal predictive per query | No (joint NLL = sum of marginals) | No |
| Exact GP (Matérn-5/2) | joint Gaussian | Yes, but fixed kernel fit per dataset | Yes, but no learned prior |
| Neural processes | joint via latent/GP head | Yes, but trained from scratch on small prior | Partly |
| GP copula on Kumo marginals | Kumo marginals + GP copula | Yes | Not consistently helpful |
| **EpICL** | warped Student-$t$ process on a TFM trunk | Yes, exact | Yes |

Key novelty: reuse a pre-trained TFM trunk, train the head on the *joint* loss, and make the dependence structure transferable via copulas.

# Experiments

- **Benchmark (§4.1)**: BeyondArena, 38 of 44 regression tasks (13 from TabArena; 6 dropped because files exceed 100 MB). Official splits (repeat 0): 31 tasks 3-fold CV, 7 time-split tasks. Tasks above 20K rows subsampled to 20K; median context 2,551 rows, up to 19K. A second protocol uses 5 random contexts with $n = 100$ and $n = 1$K, scored on blocks of up to 300 queries.
- **Baselines**: Kumo Tabular-L/S, TabICLv2, TabPFN-3, exact GP, 5-member MLP deep ensemble, GP copula on Kumo-L marginals.
- **Metrics**: joint NLL per query (main; ranked by Elo), plus marginal NLL, CRPS, MSE.
- **Pre-training/hardware**: pre-training stages mention 22K steps; timing measured on one RTX 8000 (EpICL(1) ~1.4x Kumo Tabular-L(1) time; EpICL(16) ~4.3x Kumo Tabular-L(16)).
- **Key results**:
  - EpICL variants hold the top five Elo scores on joint likelihood in every protocol; EpICL-Lat leads.
  - KumoL-Epi beats Kumo Tabular-L on joint NLL on 36 of 38 datasets (same marginals, so the gain is purely from dependence).
  - The EpICL copula transferred to TabPFN-3 and TabICLv2 lowers joint NLL on 35 of 38 datasets.
  - EpICL's own marginal NLL beats Kumo's on 22 of 38 but is worse by >0.1 nats on 12; on discrete-label datasets it is 0.65-1.5 nats worse on 5 of 7 (the authors suspect the smooth warp cannot model spikes).
- **Applications (§4.2)**:
  - *Batch active learning*: IVR acquisition under EpICL covariance is best; reaches random-acquisition error with a median of 20-30% fewer labels; joint structure matters more than the criterion; ~9x cheaper than a costlier joint alternative.
  - *Treatment-effect intervals*: calibrated group-ATE intervals about half as wide as task-trained heads at the same coverage.
  - *Aggregates*: calibrated on totals, whereas marginal laws are overconfident as group size grows.
  - *Bayes risk*: the aleatoric component estimates Bayes risk with median error <8% from ~200 context rows (a learning curve needs ~1K).
  - *Credible intervals for functionals*: valid with small contexts, too narrow with large; narrowest at equal coverage, though no baseline is calibrated.

# Limitations

- Regression only; classification extension is in the appendix.
- Exact conditioning is $O(n^3)$ in context size; RFF approximation may underestimate variance away from data.
- EpICL-Lat does not yet scale to large contexts.
- Few large-context datasets seen in training, likely hurting marginals on large contexts.
