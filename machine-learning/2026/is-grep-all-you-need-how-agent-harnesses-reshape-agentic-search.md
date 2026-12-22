# Meta Information

- URL: [Is Grep All You Need? How Agent Harnesses Reshape Agentic Search](https://arxiv.org/abs/2605.15184)
- LICENSE: [arXiv.org - Non-exclusive license to distribute](https://arxiv.org/licenses/nonexclusive-distrib/1.0/license.html) (the arXiv listing also shows CC BY 4.0)
- Reference: Sen, S., Kasturi, A., Lumer, E., Gulati, A., & Subbiah, V. K. (2026). Is Grep All You Need? How Agent Harnesses Reshape Agentic Search. arXiv:2605.15184 (cs.CL).

> [!CAUTION]
> This summary is based on a condensed extraction of the paper (ar5iv and the arXiv abstract page), not a line-by-line reading. Exact numbers beyond those quoted below, formulas and appendix details were not verified and are not reproduced.

# Overview

The paper is an empirical study of how the **retrieval strategy** (grep-style lexical search vs. vector/semantic search) interacts with the **agent harness** (the orchestration code around the LLM) and the **tool-result delivery style** (inline vs. file-based) in agentic question answering over long conversation histories.

Applicability: useful to engineers building agentic memory or search (coding-agent-style harnesses, RAG pipelines, long-term chat memory) who must choose between a grep tool and a vector index. The findings apply to long-memory conversational QA, where answers are often literal text spans. The authors explicitly do not claim that grep is better than vector search in general.

## Input / Output

| Item | Description |
|---|---|
| Input | A question $q$ (text) plus a "haystack" of past conversation sessions (39–66 sessions per item in full form) accessible only through a search tool. |
| Agent tool | Either `grep` (lexical pattern match over session text) or `vector search` (embedding similarity top-$k$ over session chunks). |
| Output | A free-text answer $a$, graded correct/incorrect by an LLM judge. |
| Metric | Accuracy (% of the 116 questions judged correct). |

# Background

- **Agentic retrieval**: the LLM decides when and how to call retrieval tools over several turns, instead of a single fixed retrieve-then-generate step as in classic RAG.
- **Lexical (grep) vs. semantic (vector) vs. hybrid**: grep matches exact strings or regexes. Vector search ranks by embedding similarity. Hybrid combines the two.
- **Harness types**: a custom LangChain-style harness vs. provider-native CLI harnesses (Claude Code, Codex, Gemini CLI).
- **Tool-result delivery**: *inline* (search output goes straight into the model's context) vs. *file-based / programmatic* (results are written to a file and the agent reads or processes them with further commands).

# Method

## Experimental procedure (calculation order)

```text
for each harness H in {Chronos, Claude Code, Codex, Gemini CLI}:
  for each model M supported by H:
    for each retrieval mode R in {grep, vector}:
      for each delivery D in {inline, file-based}:
        for each question q in the 116-question set:
          agent(H, M) answers q using only tool R, results delivered via D
          judge (GPT-4o, LongMemEval protocol) labels answer correct/incorrect
        accuracy[H, M, R, D] = correct / 116
```

Experiment 2 repeats this with the number of sessions in the searchable history limited to $n \in \{5, \dots, \text{full}\}$ (full = 39–66 sessions), adding unrelated distractor sessions progressively, comparing grep-only vs. vector-only.

## Components

- **Chronos**: the authors' custom harness. It adds structured temporal events and category-specific prompting on top of a LangChain-style agent loop.
- **Models**: Claude Opus 4.6, Claude Haiku 4.5, GPT-5.4, Gemini 3.1 Pro, Gemini 3.1 Flash-Lite.
- **Provider harnesses**: Claude Code (Claude models), Codex (GPT-5.4), Gemini CLI (Gemini models).
- **Judge**: GPT-4o, following the LongMemEval grading protocol.

## Difference from related work

Prior comparisons typically evaluate retrievers in a fixed pipeline. This paper varies the harness and delivery style while holding the data fixed, showing the retriever ranking is not independent of those choices.

# Experiments

- Dataset: a 116-question subset of **LongMemEval** (long-term conversational memory benchmark); each item has a haystack of 39–66 sessions.
- Hardware / optimizer: not applicable (inference-only evaluation; no training).
- Results (as extracted):
  - **Exp. 1, inline delivery**: grep beat vector for every harness–model pair tested. For example, on Chronos with Gemini 3.1 Flash-Lite, grep scored 86.2% vs. 62.9% for vector.
  - **File-based delivery** reordered the comparison in several cases. For example, Codex with GPT-5.4 dropped from 93.1% (inline grep) to 55.2% (programmatic grep).
  - The same model's score shifted substantially across harnesses, so harness choice mattered about as much as retriever choice.
  - **Exp. 2, distractor scaling**: grep accuracy was not monotonic in session count. Grep consistently led on Claude Code for Opus and Haiku, while vector led for Gemini 3.1 Pro on Gemini CLI. Codex vector results were incomplete and Codex grep scaling was not reported.

# Limitations and Conclusion

- Findings are limited to long-memory conversational QA, where literal text matching is favorable to grep.
- Some runs (Codex vector, Codex grep scaling) were incomplete.
- Conclusion: evaluate retrieval mechanics, harness orchestration and result delivery together, not as independent design choices.
