# Meta Information

- URL: [Log canonical threshold of du Val singularities](https://arxiv.org/abs/2312.16187)
- LICENSE: [arXiv.org - Non-exclusive license to distribute](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)
- Reference: Watanabe, Y. (2023). Log canonical threshold of du Val singularities. arXiv:2312.16187.

> [!CAUTION]
> This summary was written from a partial, machine-extracted rendering of the paper (the full text and all formulas were not available). Several numerical values below could not be verified and some look inconsistent with standard results. Check them against the original paper before relying on them.

# Overview

The paper computes the **log canonical threshold (LCT)** of the surface singularities of du Val type ($A_n$, $D_n$, $E_6$, $E_7$, $E_8$), treating the defining polynomial as a model's "error function" $K(w)$ in the sense of singular learning theory.

- **Input**: a polynomial $K(x,y,z)$ defining a du Val surface singularity at the origin of $\mathbb{C}^3$ (a 3-dimensional parameter space $w=(x,y,z)$).
- **Output**: a rational number $\lambda$ (the LCT), which in singular learning theory governs the leading term of the Bayesian free energy / generalization error ($\lambda/n$ scaling with sample size $n$).
- **Applicability**: researchers in singular learning theory who want closed-form learning coefficients for toy singular models; those studying the geometry of degenerate neural-network loss landscapes. Not a practical tool for training models.

## Background: why LCT matters in machine learning

Most learning machines (neural networks, mixture models, hidden Markov models) are *singular*: the Fisher information matrix is degenerate near the optimum, so the usual asymptotics (BIC, $d/2$ penalty) fail. In Watanabe's (S. Watanabe, 2009) theory, the zeta function

```math
\begin{align}
  \zeta(z) = \int K(w)^{z}\,\varphi(w)\,dw
\end{align}
```

has largest pole $-\lambda$. After a resolution of singularities $w = g(u)$, with local coordinates in which $K(g(u)) = u^{2k}$ and Jacobian $|g'(u)| = b(u)\,|u^{h}|$, the real LCT is

```math
\begin{align}
  \lambda = \min_j \frac{h_j + 1}{2 k_j}
\end{align}
```

(the paper states it as $\min (h_j+1)/k_j$ with its own convention for $k_j$; the factor depends on whether $K$ or $K=u^{2k}$ is used). The minimum is taken over all local charts $j$ of the resolution.

## Du Val singularities

Defining equations (as listed in the paper):

| Type | Equation |
|---|---|
| $A_n$ | $x^2 + y^2 + z^{n+1} = 0$ |
| $D_n$ | $x^2 + y^2 z + z^{n-1} = 0$ |
| $E_6$ | $x^2 + y^3 + z^4 = 0$ |
| $E_7$ | $x^2 + y^3 + y z^3 = 0$ |
| $E_8$ | $x^2 + y^3 + z^5 = 0$ |

These are the rational double points, classified by ADE (Dynkin) diagrams.

## Method (calculation order)

1. Write $K$ for the chosen type.
2. Blow up the origin, and pick the charts where the exceptional divisor is visible.
3. In each chart, compute the pullback of $K$ and the Jacobian determinant of the blow-up map.
4. If a singularity remains, blow up again (recursion).
   - $A_n$: recursive blow-ups; in the $k$-th step the Jacobian is $z_k^{2k}$.
   - $D_n$: reduced to $D_{n-2}$ by recursive resolution; $D_4$ and $D_5$ are done directly.
   - $E_6, E_7, E_8$: handled case by case.
5. Read off $(h_j, k_j)$ per chart and take the minimum of $(h_j+1)/k_j$.

Pseudocode:

```
function LCT(K):
    charts = [identity chart]
    while any chart has non-normal-crossing K∘g:
        pick such chart; blow up at the singular point
        add the resulting charts, accumulating Jacobian exponents h
    return min over charts and coordinates of (h_j + 1) / k_j
```

## Reported results

As extracted (unverified):

| Type | Stated LCT |
|---|---|
| $A_n$ | $(n+2)/(n+1)$ for even $n$; $(n+1)/n$ for odd $n$ |
| $D_4$ | $4/3$ |
| $D_5$ | $6/5$ |
| $D_n$ | stated as $(n+1)/n$ or $(n-1)/(n-2)$ (text garbled in extraction) |
| $E_6$ | $12/13$ |
| $E_7$ | $5/6$ |
| $E_8$ | $9/8$ |

> [!IMPORTANT]
> For a weighted-homogeneous $f$ with weights $w_i$, the *complex* LCT is $\min(1, \sum w_i)$, and the plain weight sum gives e.g. $E_6$: $1/2+1/3+1/4 = 13/12$ (not $12/13$), $E_7$: $19/18$, $E_8$: $31/30$. The extracted values for $E_6$–$E_8$ do not match these, which suggests either an extraction error or a different convention (e.g. real LCT with $K=f^2$). Treat the table as unconfirmed.

## Comparison with related work

| Aspect | This paper | Singular learning theory (S. Watanabe, 2009) | Related thesis work (Farrugia-Roberts, 2022; Wong, 2022) |
|---|---|---|---|
| Field | Complex numbers | Real parameter space | Real, neural networks |
| Objects | ADE surface singularities | General $K(w)$ | Two-layer networks, structural degeneracy |
| Result type | Closed-form LCT per ADE type | General theory, bounds | Case-specific learning coefficients |

## Discussion and limitations

- Because computations are over $\mathbb{C}$, the values can differ from the real-field LCT actually used for loss functions and posteriors in learning theory.
- The introduction section is described as incomplete in the extraction.
- The paper mentions possible relevance to quantum computing / quantum information, without concrete results.

# Experiments

- Dataset: none (purely theoretical; no empirical evaluation).
- Hardware / Optimizer: not applicable.
- Results: closed-form LCTs for ADE singularities as in the table above (unverified).

# References

- S. Watanabe, *Algebraic Geometry and Statistical Learning Theory* (2009)
- M. Farrugia-Roberts, *Structural degeneracy in neural networks* (Master's thesis, 2022)
- S. Wong, *From analytic to algebraic: The algebraic geometry of two layer neural networks* (2022)
- M. Reid, *The du Val singularities $A_n, D_n, E_6, E_7, E_8$* (2020)
- N. Hemelsoet, *Simple Lie algebras and singularities* (2018)
