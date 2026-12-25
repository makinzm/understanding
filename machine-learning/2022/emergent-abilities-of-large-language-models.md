# Meta Information

- URL: [Emergent Abilities of Large Language Models](https://arxiv.org/abs/2206.07682)
- LICENSE: [arXiv.org - Non-exclusive license to distribute](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html)
- Reference: Wei, J., Tay, Y., Bommasani, R., Raffel, C., Zoph, B., Borgeaud, S., Yogatama, D., Bosma, M., Zhou, D., Metzler, D., Chi, E. H., Hashimoto, T., Vinyals, O., Liang, P., Dean, J., & Fedus, W. (2022). Emergent Abilities of Large Language Models. arXiv:2206.07682 (later published in Transactions on Machine Learning Research).

> [!NOTE]
> This summary is based on the ar5iv rendering of the paper. The last ~5,000 characters of the page (end of the appendices) were not read, so appendix details are summarized only from the section list.

# Overview

The paper is a survey-style position paper. It collects results from existing large language model (LM) evaluations (GPT-3, LaMDA, Gopher, Chinchilla, PaLM, FLAN) and argues that some capabilities are *emergent*: they are absent in smaller models and present in larger ones, so they cannot be predicted by extrapolating the scaling curves of smaller models.

- **Input**: a family of LMs of increasing scale (training FLOPs, parameter count $N$, training data size $D$), plus a dataset $\mathcal{D}=\{(x_i,y_i)\}_{i=1}^{n}$ of text pairs. For each example the model receives a prompt string made of $k$ in-context exemplars $(x_j,y_j)$ followed by the query $x_i$ (or an instruction-finetuned / chain-of-thought / scratchpad variant of it).
- **Output**: per model, the model returns a decoded string (or an option index for multiple choice, or a probability in $[0,1]$ for calibration). It is scored with a task metric $P \in [0,1]$ (accuracy, exact match; BLEU for some BIG-Bench tasks). The final output of the analysis is a list of $(\log_{10}\text{FLOPs}, P)$ points. An ability is called emergent if this curve stays near the random-guess baseline up to a critical scale and then rises well above it.
- **Applicability**: relevant to researchers deciding whether to train larger models, to practitioners choosing a model size for tasks such as multi-step arithmetic or reasoning, and to safety researchers who must anticipate capabilities (and risks) that small-scale experiments do not reveal.

# Definition of Emergence

The paper's definition: an ability is emergent if it is not present in smaller models but is present in larger models. Operationally:

- Let $s$ be scale in training FLOPs (the main x-axis; parameters and data size are alternatives) and $P(s) \in [0,1]$ the task metric.
- Below a threshold $s^{*}$, $P(s) \approx P_{\text{random}}$ (a flat line).
- Above $s^{*}$, $P(s) \gg P_{\text{random}}$ (a sharp, "phase-transition"-like rise).
- Because the rise is not visible below $s^{*}$, extrapolation from small models fails. The paper contrasts this with ordinary scaling laws, where loss is a smooth power-law in $s$.

Scale is a proxy: training FLOPs approximately combine $N$ and $D$ (roughly $6ND$ for dense Transformers). The paper notes that scale is not the only factor: data quality, architecture, and training objective also matter.

# Few-Shot Prompted Tasks

Calculation order of the end-to-end analysis: (1) choose a model family and the scale axis (training FLOPs, taken from the reported values of each model), (2) choose a task and a strategy $S$, (3) if $S$ involves finetuning (FLAN-style), finetune each model before evaluating, (4) for each model build the prompt with $k$ in-context examples (no gradient updates for plain few-shot), generate or score the answer, and compute the metric, (5) plot metric against $\log_{10}$ FLOPs, (6) read off $s^{*}$ from the curve as the smallest scale at which the metric clearly exceeds the random baseline, (7) label the ability emergent if all smaller models are near the baseline.

| Task / benchmark | What it tests | Model input -> output | Reported emergence point |
|---|---|---|---|
| Arithmetic (3-digit add/subtract), BIG-Bench | Multi-digit computation | question string -> answer string (exact match) | about 2.3E+22 FLOPs (GPT-3 13B) |
| MMLU | 57-subject multiple-choice knowledge | question + options -> chosen option | about 3.1E+23 FLOPs (GPT-3 175B), 5.0E+23 (Chinchilla 70B) |
| Word in Context (WiC) | Word sense in context | two sentences + target word -> same/different sense (binary) | PaLM 540B at about 2.5E+24 FLOPs, after GPT-3 and Chinchilla stayed at chance |
| TruthfulQA | Avoiding imitative falsehoods | question -> answer (generation or multiple choice) | Gopher 280B jumps well above chance |
| Grounded conceptual mappings (BIG-Bench) | Mapping concepts into a grid world | text description of a grid -> answer string | Above chance only at largest scale |

Other BIG-Bench tasks show the same shape. The paper includes an analysis of many BIG-Bench tasks and a classification of them (appendices A and E).

# Augmented Prompting Strategies

Emergence also appears for *techniques applied at inference or finetuning time*; a technique can hurt or do nothing for small models and help only above a threshold.

| Strategy | Order of operations and input -> output | Emergence point |
|---|---|---|
| Chain-of-thought prompting | Exemplars with reasoning are put in the prompt; the model writes reasoning steps first and the final answer last; only the final answer is scored. Input: question + exemplars; output: reasoning chain + answer. Evaluated on math word problems (GSM8K) | about 1.3E+23 FLOPs (LaMDA 68B) |
| Instruction following (FLAN) | Finetune first on many tasks phrased as instructions, then evaluate on held-out task clusters. Input: instruction-phrased task; output: text | about 1.3E+23 FLOPs (68B); smaller models get worse after instruction finetuning |
| Scratchpad / program execution | Model emits intermediate computation tokens before the final answer (e.g. multi-digit addition carried out step by step). Input: operands; output: scratchpad + answer | 8-digit addition with scratchpad at about 8.9E+19 FLOPs (a 40M-parameter LM) |
| Calibration | Model is shown a question and a proposed answer and outputs $P(\text{True}) \in [0,1]$, compared with actual correctness | Better calibration at larger scale |

Pseudocode for the evaluation of a prompting strategy $S$:

```text
Input : model family M sorted by FLOPs, dataset D = {(x_i, y_i)}, n = |D|,
        strategy S, metric in [0,1], random baseline P_random
Output: curve = [(log10 FLOPs(m), score_m)], boolean emergent, threshold s_star

curve = []
for m in M:
    if S requires finetuning: m = finetune(m, S.finetune_data)   # FLAN only
    score = 0
    for (x, y) in D:
        prompt = S.build_prompt(x)        # exemplars, reasoning, scratchpad format
        y_hat  = S.extract_answer(m.generate(prompt))
        score += metric(y_hat, y)
    curve.append((log10 FLOPs(m), score / n))

s_star   = smallest scale whose score exceeds P_random by a clear margin
emergent = all scores below s_star are ~P_random and scores above are >> P_random
```

The margin used for "clearly exceeds" is judged by eye in the paper, not defined by a formula.

# Discussion

- **Possible explanations**: a task needing $l$ sequential steps may require model depth on the order of $O(l)$, so it only becomes feasible once the model has enough layers. Multi-step reasoning tasks are an example where several sub-abilities must all work before the final answer is correct.
- **Beyond scaling**: PaLM 62B reaches above-random performance on some tasks where larger GPT-3 or LaMDA models do not, showing that better data, architecture, or objectives can produce emergence at a smaller scale (appendix F). Scale is therefore sufficient in some cases but not necessary.
- **Another view via perplexity/cross-entropy**: cross-entropy loss on the evaluation data improves smoothly with scale even while the task metric sits at chance. The paper reports that emergence persists under alternative metrics, though discontinuous metrics such as exact match can exaggerate the sharpness.
- **Emergent risks**: harms such as bias, toxicity and memorization may also change with scale in unpredictable ways, and some may appear abruptly.
- **Sociological changes**: emergence motivates a shift toward general-purpose prompted models and a "scale up and see" research strategy.
- **Future directions**: further scaling, improved architectures and training, better data, better prompting, understanding why abilities emerge, and frontier tasks not yet solved by any model.

> [!CAUTION]
> The idea that emergence is an artifact of discontinuous metrics was later argued in a separate paper (Schaeffer et al., 2023, "Are Emergent Abilities of Large Language Models a Mirage?"). This note is my own pointer and is not in the summarized paper.

# Differences from Related Concepts

| Concept | Behavior with scale | Predictable from small models? |
|---|---|---|
| Neural scaling laws (Kaplan et al., 2020; Hoffmann et al., 2022) | Smooth power-law decrease of loss in $N$, $D$, compute | Yes |
| Emergent abilities (this paper) | Task metric flat at chance, then sharp rise | No |
| Grokking | Sudden generalization over *training steps* at fixed size | Axis is training time, not model scale |
| Ordinary few-shot gains | Gradual improvement | Yes |

# Experiments

- Datasets / benchmarks (sizes below come from the benchmarks' original papers, from my background knowledge, not from the ar5iv text I read; appendices A and E, which list BIG-Bench task details, were not read):
  - BIG-Bench: a collaborative suite of 200+ tasks (arithmetic, grounded conceptual mappings, etc.). It suits emergence analysis because tasks span many difficulties and models of many scales were evaluated on it.
  - MMLU: about 16k multiple-choice questions over 57 subjects (STEM, humanities, social sciences); tests broad knowledge.
  - Word in Context (WiC): binary classification of whether a word has the same sense in two sentences (about 5.4k train / 0.6k dev / 1.4k test); a chance-level task for GPT-3 and Chinchilla.
  - TruthfulQA: 817 questions written to elicit imitative falsehoods; tests truthfulness, which does not simply improve with scale.
  - GSM8K: grade-school math word problems (about 7.5k train / 1.3k test); the testbed for chain-of-thought.
  - FLAN held-out task clusters: tasks excluded from instruction finetuning to test generalization to unseen instructions; exact counts not read.
  - Training corpora of GPT-3, LaMDA, Gopher, Chinchilla and PaLM are not described in the portion I read.
- Models compared: GPT-3 (up to 175B), LaMDA (up to 137B), Gopher (up to 280B), Chinchilla (70B), PaLM (up to 540B); scale given as training FLOPs.
- Hardware / optimizer: not applicable; the paper analyses results reported in prior work instead of training new models.
- Key results: random-level performance up to roughly 1E+22 to 1E+23 FLOPs for several tasks, then above-random performance (see tables above); PaLM 62B shows that emergence is not purely determined by parameter count.
