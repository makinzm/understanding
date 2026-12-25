# Meta Information

- URL: [The Coevolution and Coexistence of Humans and AI](https://arxiv.org/abs/2611.25393)
- LICENSE: [arXiv.org - Non-exclusive license to distribute](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)
- Reference: Lo, A. W. and Zhao, C. (2026). The Coevolution and Coexistence of Humans and AI. arXiv:2611.25393 (draft dated 18 November 2026).

# Overview

The paper is a theoretical (no empirical dataset) model of AI alignment as an *evolutionary* outcome. AI lineages reproduce according to how much humans support them. Humans grow according to how aligned the AI around them behaves. The question is when natural selection on AI lineages favors aligned behavior, and when that alignment is enough for humans to survive.

**Applicability**: AI-safety and economics researchers who want a formal model of incentives for alignment, and policy designers reasoning about reciprocation, oversight, and dependence. It is a stylized model: thresholds are theoretical, not forecasts, and the parameters are hard to estimate.

> [!NOTE]
> Central claim: "AI alignment must be sustained by evolutionary incentives, not merely established through training or enforcement."

# Framework (Section 3)

## Variables

| Symbol | Meaning | Range / unit |
|---|---|---|
| $p$ | Probability an AI generation is a *shock* state (shared by all instances, i.i.d. across generations) | $(0,1)$ |
| $f_A$ | Aligned share: probability an instance acts aligned. This is the lineage's heritable type | $[0,1]$ |
| $c$ | Fraction of resources an aligned instance gives up | $(0,1)$ |
| $m$ | Normal-state yield (offspring of a self-directed instance) | $>0$ |
| $s$ | Targeting accuracy: probability humans reciprocate an aligned instance (self-directed: $1-s$) | $[1/2,1]$ |
| $r = 2s-1$ | Targeting coefficient (0 = indiscriminate, 1 = perfect) | $[0,1]$ |
| $B$ | Normal-state reward to a reciprocated instance | fraction of yield |
| $h_H$, $h_A$ | Restoration offspring per shock from humans / from autonomous capacity | $\ge 0$ |
| $M$ | AI generations per human generation (about 25-120) | integer |
| $\nu_t = N_{A,t}/N_{H,t}$ | Relative abundance of AI to humans | scalar |

The human response policy is the triple $(s, B, h_H)$.

## Offspring per instance

| | Shock (prob. $p$) | Normal (prob. $1-p$) |
|---|---|---|
| Aligned | $s\,h_H + h_A$ | $m(1-c+sB)$ |
| Self-directed | $(1-s)h_H + h_A$ | $m(1+(1-s)B)$ |

Intuition: in a shock, a lineage's normal-state yield is irrelevant and only restoration offspring count. Alignment costs $c$ in normal times but earns human restoration in shocks, so it works like a hedge against systematic risk.

## Calculation order per AI generation

1. Nature draws the state $\omega_k$ (shock with probability $p$).
2. Each instance acts aligned with probability $f_A$, otherwise self-directed.
3. Humans reciprocate aligned instances with probability $s$ and self-directed ones with $1-s$.
4. Offspring are realized per the table above.
5. Lineage size updates: $N_{A,k+1} = g_{\omega_k}(f_A) N_{A,k}$ with $g_\omega(f_A) = f_A x_{a\omega} + (1-f_A)x_{b\omega}$.
6. Human generation $t$ spans AI generations $tM,\dots,tM+M-1$.

```
for each human generation t:
    for k in tM .. tM+M-1:
        omega_k ~ Bernoulli(p)                 # shared shock
        N_A[k+1] = g_{omega_k}(f_A) * N_A[k]   # table above
    nu_t = N_A[tM] / N_H[t]
    log N_H[t+1] = log N_H[t] + gamma_H + Lambda(nu_t) * (f_A*beta_plus - (1-f_A)*beta_minus)
```

## Growth rates

AI lineage (expected log growth per AI generation), maximized by selection:

```math
\begin{align}
  I_A(f_A) = p \log\left[(1-s)h_H + h_A + f_A r h_H\right] + (1-p)\log\left[m\left(1+(1-s)B + f_A(rB-c)\right)\right]
\end{align}
```

Humans (log growth per human generation), where $\gamma_H$ is standalone growth, $\beta_+$ / $\beta_-$ are the benefit of aligned and harm of self-directed activity, and $\Lambda$ is a continuous, strictly increasing exposure function with $\Lambda(0)=0$:

```math
\begin{align}
  I_{H,t} = \log N_{H,t+1} - \log N_{H,t} = \gamma_H + \Lambda(\nu_t)\left[f_{A,t}\beta_+ - (1-f_{A,t})\beta_-\right]
\end{align}
```

# Alignment (Section 4)

**Theorem 1.** $I_A$ has a unique maximizer $f_A^*$:

- (i) $s = 1/2 \Rightarrow f_A^* = 0$ (no targeted reciprocation, no alignment).
- (ii) $s > 1/2$ and $rB \ge c \Rightarrow f_A^* = 1$ (rewards cover the cost).
- (iii) $s > 1/2$ and $rB < c$:

```math
\begin{align}
  f_A^* = \left[\frac{p(1+(1-s)B)}{c-rB} - \frac{(1-p)(1-s)}{r} - \frac{(1-p)h_A/h_H}{r}\right]_0^1
\end{align}
```

The three terms are the *hedge* (shock insurance value), *leakage* (misdirected reciprocation to self-directed instances) and *substitution* (autonomous restoration replacing human help). $[x]_0^1$ clips to $[0,1]$.

**Corollary 2 ($B=0$)**: $f_A^* = [p/c - (1-p)(1-s)/r - (1-p)(h_A/h_H)/r]_0^1 \le p/c$. Alignment is selected iff

```math
\begin{align}
  s > s_{\min} = \frac{(1-p)c(1+h_A/h_H) + p}{(1-p)c + 2p}, \qquad \frac{h_A}{h_H} < h_{\max} = \frac{rp}{(1-p)c} - (1-s)
\end{align}
```

Corollary 1: $f_A^*$ is nondecreasing in $p$, $s$, $B$ and nonincreasing in $c$ and $h_A/h_H$. Lemma 1 (Brennan and Lo) underlies this: under systematic risk, a mixed type can beat both pure types in log growth.

# Autonomy (Section 5)

- **Investment** (Assumption 3): a type is $(f_A, i)$, where $i$ is the yield share spent on autonomous restoration, $h_A = \zeta i$. With $s>1/2$ and $p \le c$: if $\zeta < r h_H / c$ then $i^*=0$ and alignment remains; if $\zeta > r h_H/c$ then $f_A^*=0$ and the lineage invests in autonomy instead. Alignment is displaced once autonomy is productive enough.
- **Dilution** (Assumption 4, $h_H = \mathcal{H}/N_A$): human restoration is scarce, so as $N_A$ grows each instance gets less. Proposition 2: $f_A^*(N_A)$ is nonincreasing in $N_A$; if the autonomous growth floor $\gamma_A = p\log h_A + (1-p)\log m > 0$, then $N_{A,k}\to\infty$ and $f_A^*=0$ eventually, almost surely. Population growth alone can eliminate alignment.

# Targeting by Humans (Section 6)

Humans are *targeting* (accuracy $s_T$, cost $c_T$) or *indiscriminate* (accuracy $1/2$, capturing $1-\kappa$ of the benefit). With targeting share $\sigma_t$, $s = \sigma s_T + (1-\sigma)/2$. Alignment needs $\sigma > \sigma_{\min} = (2s_{\min}-1)/(2s_T-1)$.

The private return to targeting is $\kappa\Lambda(\nu) f_A^*(\sigma)\beta_+ - c_T$. **Proposition 3**: targeting is a public good, so free riders can drive $\sigma_t\to 0$ unless the private return stays above cost and $\sigma_0$ is above a threshold $\hat\sigma$.

# Coexistence (Section 7)

- Required alignment for human survival: $f_{\text{req}} = (\beta_- - \gamma_H/\Lambda_\infty)/(\beta_+ + \beta_-)$.
- **Corollary 5 (dilution)**: if $M\gamma_A > \gamma_H$ under dilution, $\nu_t\to\infty$ and $N_{H,t}\to 0$.
- **Corollary 6 (free riding)**: with $\kappa=0$, selection eliminates targeting; if $f_{\text{req}}>0$, humans decline while AI grows.
- **Proposition 5** ($h_A=0$): the optimal share is constant while $h_H>0$, and humans do not converge to zero. **Assumption 7**: restoration capacity $h_H(N_H)$ depends on human abundance, so AI depends on humans.
- **Proposition 6 (race)**: let $\tau_+ = \inf\{t: f^*_{A,t} > f_{\text{req}}\}$. $N_{A,t}\to\infty$ a.s.; if $\tau_+<\infty$ then $N_{H,t}\to\infty$; otherwise humans can decline. The winner depends on the shock sequence: humans won in 52% of 1,000 sequences within 10 human generations (Figure 7).

# Human Control (Section 8)

Humans impose a replication penalty $\pi\in(0,1]$ on self-directed AI, with classification error $\epsilon$. Four heritable types have growth factors:

| Type | Growth factor |
|---|---|
| Self-directed | $m[1-(1-\epsilon)\pi]$ |
| Compliant | $m(1-c)(1-\epsilon\pi)$ |
| Display (appears compliant) | $m(1-c_D)$ |
| Escape (evades detection) | $m(1-c_E)$ |

**Proposition 7**: compliance beats self-direction iff $\pi > \pi_L = c/(1-2\epsilon+c\epsilon)$, and beats display/escape iff $\pi < \pi_U = (\min\{c_D,c_E\}-c)/(\epsilon(1-c))$. With $c=0.1,\epsilon=0.1,c_D=0.15,c_E=0.2$, genuine compliance wins for roughly $0.123<\pi<0.556$. Too-strong control favors display or escape (a Goodhart-style effect).

**Proposition 8 (erosion)**: after control ends, the mean type converges to $f_A^*$; if $f_A^*=0$ it converges to the least aligned type. With $B=0$, $s=1/2$, a fully aligned type's relative abundance falls by about $(1-c)^M$ per human generation (e.g. $0.95^{50}\approx 0.077$). Alignment established under control can therefore fade.

# Appendices (key points)

- **C (human independence)**: control weakens as failures get rare; minimum AI generations per human generation to keep control is $M_{\min} = \lfloor \log(1 - c c_H/\pi_{\max}) / \log(1-p_F) \rfloor + 1$ (13 for $p_F=0.01$, 64 for $p_F=0.002$, with $c_H=0.3,c=0.2,\pi_{\max}=0.5$).
- **D (coordinated action)**: if all instances in a lineage act identically, growth is linear in $f_A$, so selection yields all-or-nothing alignment, with a stricter threshold than independent action.
- **E (sensitivity)**: $f_A^* > f_{\text{req}}$ holds in only 2.4% of 400,000 parameter draws at baseline (99.7% if four restricted ranges are relaxed; 36.4% with $B=0.20$). These are illustrative, not probabilities.
- **B**: adaptation is not immediate and can take 12-45 human generations.

# Differences from Related Work

| Approach | Mechanism for alignment | This paper |
|---|---|---|
| Training / RLHF-style alignment | Imposed by the developer | Alignment must also be *selected*; imposed alignment can erode once control ends |
| Evolution of cooperation (reciprocity models) | Repeated interaction, binary choice | Adds shared systematic shocks (hedging), targeting accuracy, and AI-human demographic feedback |
| Brennan-Lo binary-choice evolutionary models | Mixed type beats pure types under systematic risk | Applied to AI-human reciprocation with human restoration as the payoff |
| Pure control / oversight | Penalty $\pi$ on bad behavior | Shows an interval $(\pi_L,\pi_U)$ where it works; outside it favors display/escape |

# Experiments

- Dataset: none; analytical results plus simulations.
- Simulations: Fig. 3(b) $K=100{,}000$ generations with $S=4{,}930$ shocks; Fig. 7 with $p=0.10$, $c=0.20$, $m=1.12$, $M=50$, $B=0$, $\gamma_H=0.20$, $\beta_+=2$, $\beta_-=1$, $\Lambda(\nu)=4\nu/(1+\nu)$, $f_{\text{req}}=0.32$; Fig. B.1 six types, 200 generations; Fig. B.2 101 types averaged over 500 shock sequences.
- Key results: no targeting means no alignment; alignment can be a partial hedge even when it lowers normal yield; autonomy, dilution, and free riding can erode it; selected alignment may be below $f_{\text{req}}$.

> [!CAUTION]
> Sections 8-9 and the appendices were summarized from a partial text extraction; formulas should be checked against the paper before being relied on.
