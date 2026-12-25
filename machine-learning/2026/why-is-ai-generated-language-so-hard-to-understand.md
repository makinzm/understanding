# Meta Information

- URL: [Why is AI-generated language so hard to understand?](https://arxiv.org/abs/2610.29162)
- LICENSE: [arXiv.org - Non-exclusive license to distribute](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)
- Reference: Clark, T. H., Martin, M. B., & Mahowald, K. (2026). Why is AI-generated language so hard to understand? arXiv preprint arXiv:2610.29162.

> [!CAUTION]
> This summary is based on the ar5iv rendering as extracted by a summarizer; the final ~3k characters (likely appendix/references) were not read, and exact numbers are intentionally omitted. Check the paper for precise values.

# Overview

The paper asks whether text written by frontier LLMs is measurably harder for humans to process than human text, and why. It proposes two hypotheses:

- **H1**: frontier LLMs overuse linguistic features known from psycholinguistics to increase comprehension difficulty.
- **H2**: post-training for math, code, and reasoning (RLVR-style) applies a pressure toward information density (short, compressed output) rather than communicative success, which causes H1.

Applicability: useful to people who train or evaluate LLM post-training recipes (reward design, length penalties), to writers/editors judging AI text readability, and to psycholinguists studying processing difficulty. The findings are for English only.

# Experiment 1: Features in AI conversations

## Input / Output

- Input: a text $t$ (an LLM response or a human reference text) in chat, coding-conversation, or essay settings.
- Output: per-text rates of difficulty-linked features, compared across sources (LLM vs. human vs. round-trip-translated paraphrase).

## Features measured

| Feature | Why it is hard for humans |
|---|---|
| Unattested / low-frequency n-grams (e.g. bigrams) | Low predictability raises surprisal |
| Long dependency length (standardized per sentence-length bin, weighted by the Wikipedia length distribution) | Memory cost of long-distance dependencies |
| Object relative clauses (incl. reduced ones) | Known to be harder than subject relatives |
| Stacked noun compounds | Hidden relations between nouns must be inferred |
| Denominal verbs | Novel verb use requires inference |
| Inanimate subjects with animate verbs | Atypical argument structure |

## Procedure (calculation order)

```text
for each source S in {14 LLMs, human corpora}:
    collect texts in chat / coding / essay settings
    parse with a dependency parser (spaCy-style); score n-grams with an LM (KenLM-style)
    compute per-feature rates (per sentence/token)
    for control: round-trip translate the texts English -> Japanese -> English (NLLB-200)
        (meaning-preserving paraphrase baseline)
compare rate(S) against rate(paraphrase) and rate(human)
```

## Datasets

- New AI conversation corpus: chat topics, conversations over five code repositories, and essays for seven PERSUADE 2.0 assignments.
- Human baselines: OpenSubtitles (chat-like speech), StackExchange (coding Q&A), PERSUADE 2.0 student essays.
- Models: nine frontier/near-frontier models in the headline comparison (14 in the broader study), incl. Llama and Olmo base/instruct/Think variants.

## Key findings

- Most frontier models use unattested bigrams, inanimate subjects, denominal verbs, and reduced object relatives more than round-trip paraphrases and, in most cases, more than humans.
- Llama and Olmo base/instruct models change least under round-trip translation; Olmo Think behaves like the frontier models, consistent with H2 (reasoning post-training matters).

> [!IMPORTANT]
> The round-trip translation control is the novel part: it separates "AI text is different" from "any rewording changes these statistics".

# Experiment 2: Length penalty fine-tuning

## Setup

- Model: Qwen2.5-1.5B-Instruct, trained with GRPO on a sentence-generation task with syntactic alternations (a short variant vs. a long variant of the same meaning).
- Hyperparameters varied: KL coefficient $\beta$ and per-token length penalty $\lambda$.

## Objective

With reference policy $\pi_{ref}$, reward $r(x,y) = \text{correct}(y)\cdot\text{format}(y) - \lambda |y|$ (where $|y|$ is completion length in tokens):

```math
\begin{align}
  \max_\pi \; \mathbb{E}_{y\sim\pi}[r(x,y)] - \beta\, D_{KL}(\pi \,\|\, \pi_{ref})
\end{align}
```

The optimum is $\pi^*(y) \propto \pi_{ref}(y)\exp(r/\beta)$, so the log-odds of choosing a short vs. long variant shift by $\lambda\Delta/\beta$, where $\Delta$ is the token-count difference between variants.

## Findings

- A length penalty pushes the model toward the shorter variant of trained alternations.
- Without KL regularization ($\beta \to 0$) the preference becomes near-categorical.
- Part of the shift transfers to constructions not trained on, supporting H2 as a causal mechanism for density-driven unnatural language.

# Differences from related work

- Prior work on LLM "idiosyncrasies" (word choice, style tics) mostly attributes them to RLHF preference data; this paper links them to processing-difficulty features and to RLVR/reasoning post-training, with a causal fine-tuning probe.
- Uses psycholinguistic pressures (dependency length minimization, uniform information density) as the yardstick, which models trained on human text normally respect.

# Limitations

English only; few random seeds; the fine-tuning study uses a small model and a proxy task, so causal claims about frontier models remain suggestive.
