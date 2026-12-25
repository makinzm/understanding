# Meta Information

- URL: [Almost Bayesian: Dynamics of SGD Through Singular Learning Theory](https://arxiv.org/abs/2503.22478)
- LICENSE: [arXiv.org - Non-exclusive license to distribute](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html) (the arXiv v2 HTML page lists CC BY 4.0 for the paper itself)
- Reference: Hennick, M. and De Baerdemacker, S. (2025). Almost Bayesian: Dynamics of SGD Through Singular Learning Theory (earlier title: "Almost Bayesian: The Fractal Dynamics of Stochastic Gradient Descent"). arXiv:2503.22478 (v2, March 2026).

# Overview

The paper asks how the late-stage dynamics of stochastic gradient descent (SGD) relate to Bayesian sampling of the weights. It models SGD as (sub-)diffusion on a porous, fractal medium whose geometry is given by the local learning coefficient (LLC) from singular learning theory (SLT). The main result is that the local steady state of SGD is a *tempered* Bayesian posterior, where the temperature depends on how accessible the region is to the diffusion.

**Applicability.** The theory targets researchers studying training dynamics, developmental interpretability and SLT. It applies to the late stage of training (near an approximate steady state), the large-batch regime, a small learning rate, and plain SGD. The paper states that adaptive optimizers such as Adam are not covered by the theory (multiple spectral dimensions over training).

# Setting and Notation

| Symbol | Meaning | Shape / type |
|---|---|---|
| $w \in W$ | network parameters ($W$ compact) | $\mathbb{R}^{d}$ |
| $\mathcal{L}[\mathcal{X}, w]$ | population loss, $\mathbb{E}_{\mathcal{X}}[L(x,w)]$ | scalar |
| $\mathcal{L}_m[X_m, w]$ | empirical loss on a mini-batch $X_m$ of size $m$ | scalar |
| $\gamma$ | learning rate (called friction in the FPE) | scalar |
| $p(w,t)$ | density over weights at time $t$ | scalar field on $W$ |
| $D$ | diffusion coefficient | tensor in general, scalar after Lemma 3.1 |
| $\lambda(w)$ | local learning coefficient (LLC), a local fractal (mass) dimension | scalar |
| $d_s$ | spectral dimension of the diffusion | scalar |
| $d_{\text{walk}}$ | walk dimension | scalar, $>2$ means sub-diffusion |
| $\xi$ | characteristic (coarse-graining) length scale | scalar |
| $\alpha$ | order of the Caputo fractional derivative, $0<\alpha<1$ | scalar |

# Method (in calculation order)

## 1. Langevin view of SGD and anomalous diffusion

SGD is written as a Langevin SDE with gradient drift and anisotropic Gaussian noise:

```math
\begin{align}
  \frac{dw}{dt} = -\gamma \nabla \mathcal{L}(w_{t-1}) + \Sigma_{w_{t-1}}
\end{align}
```

Brownian motion gives a displacement $R(t) \propto t^{1/2}$. Empirically (the paper's own experiments, plus Chen et al. 2021) weights are super-diffusive early in training and sub-diffusive later, $R(t) \propto t^{1/\nu}$ with $\nu \ge 2$. With momentum and weight decay, $R(t) \propto \ln t$ ("ultra-slow", Hoffer et al. 2018) can also occur, and it appears as a limit of power-law sub-diffusion.

## 2. Fractional Fokker-Planck equation (FFPE)

The Fokker-Planck equation is the deterministic evolution of the distribution of the SDE:

```math
\begin{align}
  \frac{\partial p(w,t)}{\partial t} = \nabla \cdot \big( D(w,t) \nabla p(w,t) - \gamma\, p(w,t) \nabla \mathcal{L}(w) \big)
\end{align}
```

To model sub-diffusion, the time derivative is replaced by the Caputo derivative $\mathcal{D}_t^{\alpha} f(t) = \frac{1}{\Gamma(1-\alpha)} \int_0^t \frac{f'(\tau)}{(t-\tau)^{\alpha}} d\tau$, which gives:

```math
\begin{align}
  \mathcal{D}_t^{\alpha}\, p(w,t) = \nabla \cdot \big( D(w,t) \nabla p(w,t) - \gamma\, p(w,t) \nabla \mathcal{L}_m[w] \big)
\end{align}
```

The authors do not add a space-fractional term for early super-diffusion. If probability mass is conserved, the steady state does not depend on the early phase. That phase only affects relaxation and crossover times.

## 3. Geometry: local learning coefficient as fractal dimension

Take the loss to be the KL divergence $\mathcal{K}[w]$, with a ball around a true parameter $w^*$ where $\mathcal{K}[w^*]=0$. Define the volume of near-optimal parameters, with $\rho$ a prior:

```math
\begin{align}
  V(\epsilon) &= \int_{\{\mathcal{K}[w] < \epsilon\} \cap B_r(w^*)} \rho(w)\, dw \\
  \lambda(w^*) &= \lim_{\epsilon \to 0} \frac{\log \big( V(a\epsilon) / V(\epsilon) \big)}{\log a} \\
  V(\epsilon) &\propto \epsilon^{\lambda(w^*)}
\end{align}
```

In the diffusion picture, $\lambda$ acts as a local Minkowski-Bouligand (mass) fractal dimension of the porous medium near a possibly degenerate critical point. A small $\lambda$ means a large volume of low-loss parameters.

## 4. Spectral dimension and walk dimension

- **Definition 3.1 (spectral dimension):** the volume of states reached by diffusion grows as $V_s(t) \sim t^{d_s/2}$. For vanilla SGD a single asymptotic value $d_s = d_s^{\infty}$ is used.
- **Definition 3.2 (walk dimension):** $R(t) \sim t^{1/d_{\text{walk}}}$, with $d_{\text{walk}} > 2$ for sub-diffusion.
- **Theorem 3.1 (Alexander-Orbach relation, restated):** near critical points

```math
\begin{align}
  d_{\text{walk}}(t) = \frac{2\lambda(w_t)}{d_s}
\end{align}
```

It holds locally for media that are homogeneous at small scale, so it need not hold early in training when there are no nearby saddles.

## 5. Diffusion coefficient

- **Theorem 3.2 (pore-scale):** near a point with a positive semidefinite Hessian and an isotropic $D$ along degenerate directions, the first-passage time through a small ball scales as $T(\varepsilon) \propto \epsilon^{\lambda(w^*)} / (D C)$, where $C$ is the "capacitance" of the escape set.
- **Lemma 3.1 (informal):** for reasonable learning rates in the large-batch regime, the diffusion tensor can be approximated by a scalar function late in training.
- **Lemma 3.2 and Corollary 3.1:** at coarse-graining scale $\xi$, $D_\xi = \xi^{2 - d_{\text{walk}}}$, so

```math
\begin{align}
  D_\xi(w) = \xi^{\,2 - \frac{2\lambda(w_t)}{d_s}}
\end{align}
```

The paper notes that this appears to contradict Theorem 3.2 (small $\lambda$ gives a larger $D_\xi$). It resolves this by observing that $d_s$ is bounded above by $\lambda$ (Lemma 3.4).

## 6. Steady state and the tempered posterior

- **Lemma 3.3:** on a region where $D_\xi$ is approximately constant (equivalently $\lambda$ is locally constant, i.e. away from phase transitions), a steady state of the FFPE satisfies

```math
\begin{align}
  p_s(w) \propto \exp\!\left( -\frac{\gamma\, \mathcal{L}_m[w]}{D_\xi} \right)
\end{align}
```

- **Corollary 3.2:** with $\gamma = 1$ and log-loss $\mathcal{L}$, $p_s(w)^{m D_\xi} \propto p(X_m \mid w)$, so

```math
\begin{align}
  p(w \mid X_m) = \frac{\rho(w)\, p_s(w)^{m D_\xi}}{Z_{m D_\xi}}
\end{align}
```

SGD therefore samples the Bayesian posterior with the likelihood tempered by an accessibility-dependent factor $D_\xi$. SGD concentrates in places the diffusion can reach, not in all of the posterior mass.

- **Lemma 3.4 / Corollary 3.3:** for non-convex, non-constant $\mathcal{L}$ in the small-learning-rate regime, $d_s \le \lambda(w(t))$ as $t \to \infty$, and $d_s \le \bar\lambda$ with the time-average $\bar\lambda = \lim_{\tau\to\infty} \frac{1}{\tau}\int_0^{\tau} \lambda(w(t))\,dt$. Intuition: large local volume (small $\lambda$) traps SGD.

## Pseudocode of the empirical protocol

```text
Input : model, dataset, SGD hyperparameters (lr gamma, batch m)
for each run (random init):
    train with SGD; every 100 steps:
        lambda_hat <- LLC estimate (SGLD-based estimator of van Wingerden et al. 2024)
        log R(t) = ||w_t - w_0||            # total weight displacement
    lambda_final <- mean of the last 10 LLC estimates
    fit  log R(t) = (d_s / (2*lambda)) * log t + c   by linear regression  -> d_s
check: d_s <= lambda_final (Lemma 3.4); sub-diffusion exponent alpha; R^2 of the fit
posterior test: SGD solutions -> cluster -> SGLD seeded at best SGD solutions
    compare cluster masses of SGD, tempered SGD (scale xi), SGLD posterior
```

# Experiments

- **Datasets and models:**
  - MNIST: 10,000-image subset with a 50/50 train/test split, fully connected ReLU networks with batch norm. One set uses 50 identical models with different initializations (100 epochs, batch 256, lr 0.001). The other uses 18 architectures of different depth and width (250 epochs).
  - Tiny ImageNet (200 classes, 64x64, rescaled to 224x224) for fine-tuning pretrained ResNet18, ResNet34 and VGG11 with a new 200-way head. Training starts with Adam (lr 1e-3, weight decay 1e-4, batch 128, up to 20 epochs, early stop) and then switches to SGD (lr 1e-5, 2000 steps).
  - TinyStories for TinyStories-1M, TinyLlama-15M and TinyStories-33M. Each is trained 1000 steps with batch 16 and lr 1e-5.
  - Moons toy dataset (512 samples, noise 0.2, batch 128) with a 2x64 ReLU network, SGD lr 0.01 for 200 epochs, 500 initializations. This is used for the posterior-concentration test against SGLD (1000 draws, 200 burn-in, lr 1e-5).
  - Other appendices contain CIFAR experiments, Adam ablations and modular-division style settings.
- **LLC estimator:** SGLD with lr 1e-5, localization 100, 1 chain, 400 draws, no burn-in.
- **Hardware:** one NVIDIA RTX A4000, Xeon W-2223, 32 GB RAM, about 30 GPU-hours in total.
- **Key results:**
  - The sub-diffusion fit is accurate (R^2 about 0.98 to 1) for models trained to convergence, and $d_s \le \lambda$ holds across the MNIST architectures (the log of mean displacement correlates strongly with the average LLC). For example, TinyStories-1M had $\lambda = 32$, $d_s \approx 21.4$ and $\alpha \approx 0.33$.
  - SGD solutions on moons concentrate in lower-LLC clusters. After tempering at $\xi = 0.5$, the SGD distribution matches the SGLD posterior: KL 0.009, Wasserstein 0.002, JS 0.003.
  - Fine-tuning with Adam followed by low-lr SGD is still reasonably predicted by the theory.

# Differences from Related Work

| Work | Relation to this paper |
|---|---|
| Mandt et al. 2016 (SGD as Ornstein-Uhlenbeck, Bayesian link) | Requires quadratic (non-degenerate) minima. This paper handles degenerate minima through the LLC. |
| Chen et al. 2021 (anomalous diffusion of DNN learning) | Observes early super-diffusion and later sub-diffusion empirically. This paper adds a theoretical porous-media / FFPE model. |
| Camuto et al. 2021; Simsekli et al. 2021 (fractal structure of SGD) | Use iterated function systems and Feller processes with heavy tails. This paper uses a fractional FPE with the LLC as the fractal dimension. |
| Mingard et al. 2020 (SGD vs. Bayesian sampling) | Observed the similarity empirically. Here it is explained as tempering by $D_\xi$. |
| Standard SLT (Watanabe) | Describes the Bayesian posterior and generalization via $\lambda$. This paper adds the SGD dynamics on top of that geometry. |

# Limitations (stated by the authors)

- Adaptive optimizers (for example Adam) can show several spectral dimensions during training, and the theory is only a special case of a more general one.
- It assumes an approximate steady state exists. Label noise can produce a non-equilibrium steady state, and time-to-equilibrium is left for future work.
- Large batch size and small learning rate are assumed for the scalar-diffusion approximation.
