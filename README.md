# rag-eval-aiact

On a sealed 100-question test set, hybrid retrieval with a cross-encoder reranker reached recall@5 of 0.869 (95% CI 0.798-0.933) against 0.647 for BM25, but was not distinguishable from dense retrieval alone (0.851); Claude Haiku 5.5 answering from its top five units cited 0.809 of the gold units at citation precision 0.452 and abstained correctly on 23 of 25 unanswerable questions.

Retrieval-augmented question answering over the EU AI Act (Regulation (EU) 2024/1689), built around an evaluation harness: a hand-written question set with gold legal units, separate retrieval and answer metrics, an ablation table, and a CI gate that blocks retrieval regressions. The evaluation protocol was frozen before any result was computed ([PROTOCOL.md](PROTOCOL.md)); the test split was run once.

## Results

Output of `make eval`, copied verbatim. Intervals are 95%: percentile bootstrap over questions for means, Wilson for proportions.

```text
test split: 75 answerable and 25 unanswerable questions; 95% intervals.

| Retrieval | Chunking | recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| BM25 | legal units | 0.647 [0.540, 0.753] | 0.518 [0.427, 0.611] | 0.557 [0.470, 0.645] |
| Dense | legal units | 0.851 [0.769, 0.924] | 0.732 [0.649, 0.810] | 0.755 [0.679, 0.825] |
| Hybrid (RRF) | legal units | 0.776 [0.684, 0.862] | 0.597 [0.512, 0.683] | 0.643 [0.561, 0.722] |
| Hybrid + reranker | legal units | 0.869 [0.798, 0.933] | 0.732 [0.653, 0.809] | 0.756 [0.686, 0.825] |
| Hybrid + reranker | fixed 256/32 | 0.767 [0.673, 0.853] | 0.461 [0.384, 0.539] | 0.542 [0.470, 0.613] |

Paired recall@5 differences (95% CI):
- dense/units - bm25/units: 0.204 [0.100, 0.311]
- hybrid/units - bm25/units: 0.129 [0.042, 0.218]
- rerank/units - bm25/units: 0.222 [0.129, 0.320]
- rerank/units - rerank/fixed: 0.102 [0.027, 0.184]

| Retrieval | Chunking | citation precision | citation recall | abstention accuracy | false abstention |
|---|---|---|---|---|---|
| BM25 | legal units | 0.405 [0.328, 0.483] | 0.640 [0.533, 0.747] | 0.880 [0.700, 0.958] | 0.173 [0.104, 0.274] |
| Dense | legal units | 0.509 [0.434, 0.586] | 0.798 [0.707, 0.880] | 1.000 [0.867, 1.000] | 0.040 [0.014, 0.111] |
| Hybrid (RRF) | legal units | 0.436 [0.359, 0.514] | 0.702 [0.600, 0.800] | 0.960 [0.805, 0.993] | 0.080 [0.037, 0.164] |
| Hybrid + reranker | legal units | 0.452 [0.390, 0.517] | 0.809 [0.727, 0.887] | 0.920 [0.750, 0.978] | 0.000 [0.000, 0.049] |
| Hybrid + reranker | fixed 256/32 | 0.396 [0.336, 0.457] | 0.771 [0.680, 0.858] | 1.000 [0.867, 1.000] | 0.067 [0.029, 0.147] |

Per query, p50 / p95: retrieval ms (Apple M5 Max CPU), generation ms, generation USD.

| Retrieval | Chunking | retrieval ms | generation ms | generation USD | total USD |
|---|---|---|---|---|---|
| BM25 | legal units | 1 / 1 | 2178 / 3232 | 0.00020 / 0.00042 | 0.0222 |
| Dense | legal units | 281 / 313 | 2213 / 3020 | 0.00021 / 0.00041 | 0.0233 |
| Hybrid (RRF) | legal units | 275 / 309 | 2126 / 3340 | 0.00022 / 0.00043 | 0.0246 |
| Hybrid + reranker | legal units | 8309 / 10792 | 2181 / 3518 | 0.00029 / 0.00053 | 0.0313 |
| Hybrid + reranker | fixed 256/32 | 7323 / 7678 | 2136 / 3067 | 0.00027 / 0.00034 | 0.0269 |
```

How to read it:
- **Retrieval.** Dense, Hybrid and Hybrid + reranker all beat BM25 (paired intervals exclude 0). The reranker's lead over dense retrieval alone is small and not separated: +0.018 recall@5, paired 95% CI [-0.036, 0.071]. This comparison was not pre-registered and is reported as exploratory. Fusing BM25 into the dense list without a reranker made recall worse, not better: 0.776 against 0.851, paired difference -0.076 [-0.153, -0.007] (also exploratory).
- **Chunking.** On the selected variant, legal units beat fixed 256-token windows by 0.102 recall@5 (paired CI [0.027, 0.184]), and the gap in MRR@10 is larger (0.732 against 0.461).
- **Answers.** Better retrieval mostly showed up as fewer false abstentions and higher citation recall. Citation precision stayed below 0.51 everywhere, because the model adds supporting units that are not in the minimal gold set; recitals are about half to two thirds of these extra citations (68 of 115 for the selected configuration).
- **Cost.** The whole test run (500 answers) cost 0.128 USD, and all paid calls in the project, pilot and dev answers included, 0.148 USD of the 20 USD cap. Every answer finished normally (`end_turn`); no call was retried.

### What goes wrong

The twelve lowest-scoring test answers of the selected configuration (Hybrid + reranker, legal units), by citation recall and precision, fall into three groups:

| Stage | Questions | What happened |
|---|---|---|
| Retrieval | test-050, test-061, test-081, test-091, test-093, test-094 | No gold unit in the top 5. In four cases the context was mostly recitals, and the model answered from them instead of abstaining; in test-093 it answered a deployer question from the provider-side Art. 14(4). |
| Citation format | test-003, test-010, test-027, test-054 | The gold unit was retrieved and the answer is correct, but cites a sub-point such as `[Art. 7(3)(a)]`, which is not a unit reference, so it scores 0 under the strict rule. Mapping sub-points to their paragraph (exploratory, not the protocol metric) would raise citation recall from 0.809 to 0.862 and precision from 0.452 to 0.486. |
| Abstention format | test-014, test-029 | Unanswerable questions where the model correctly said the detail is missing, but explained why instead of outputting only `NOT_IN_DOCUMENT`, which counts as a non-abstention. |

## Reproduce

```bash
make setup   # install pinned dependencies with uv
make data    # verify the pinned source file and rebuild data/processed/units.jsonl
make eval    # rebuild the tables above from the committed test traces (no models, no API calls)
```

`make eval` scores the committed rankings and answers in `results/test/`; it prints the tables above exactly. Re-running retrieval needs the pinned models (`make eval-dev`, `make gate`); re-running generation is paid and needs `ANTHROPIC_API_KEY` in a gitignored `.env` (`make pilot`, `make judge-pool`; `make test-run` is the one-time test run and refuses to start without `CONFIRM=test-run`).

## Method

- **Corpus.** The English XHTML of Regulation (EU) 2024/1689, pinned to one Publications Office manifestation and verified by SHA-256 (see [data/NOTICE.md](data/NOTICE.md)). The parser splits it into 894 legal units with stable IDs (article paragraphs such as `art-6-1`, Art. 3 definitions, whole articles without numbered paragraphs, recitals `rct-27`, annex points `anx-III-1`). Tests check the counts (113 articles, 180 recitals, 13 annexes), ID uniqueness and that no text is dropped or duplicated.
- **Questions.** 150 English questions written by the author from the official text: 50 dev (38 answerable, 12 unanswerable) and 100 test (75 answerable, 25 unanswerable). Each answerable question has the minimal set of gold units; 26 questions need more than one unit. Unanswerable questions ask for details the Act leaves to standards, national law or later events. The test split is sealed by its SHA-256; the loader refuses it without an explicit unseal flag.
- **Retrieval.** Four variants over legal units: BM25 (`bm25s`), dense (`BAAI/bge-m3`), Hybrid (reciprocal rank fusion, k=60) and Hybrid + reranker (`BAAI/bge-reranker-v2-m3` over the Hybrid top 50), all with pinned revisions on CPU. The variant was selected on dev by a rule fixed in advance (highest recall@5, ties within 0.03 broken by MRR@10): Hybrid + reranker. The chunking ablation runs that variant on fixed 256-token windows with 32-token overlap instead of legal units; as planned, chunking is compared only on the selected variant, so three cells of the 4 x 2 grid are intentionally empty.
- **Generation.** Claude Haiku 5.5 (`claude-haiku-5-5`, Messages API, thinking disabled, 512 output tokens) gets the question and the top five retrieved records with their references, and must cite every claim as `[Art. 6(2)]` or answer exactly `NOT_IN_DOCUMENT`.
- **Metrics.** Retrieval: recall@5 (fraction of a question's gold units in the top 5), MRR@10, nDCG@10 on answerable questions. Answers: citation precision and recall against the gold units (macro-averaged over answerable questions; an unknown reference counts as a wrong citation), abstention accuracy on unanswerable questions, false abstention on answerable ones. 95% intervals: percentile bootstrap over questions (10,000 resamples, seed 0) for means, Wilson for proportions; paired bootstrap for differences between configurations.
- **Faithfulness judge.** Not reported yet. Section 7 of the protocol includes the judge only after the author hand-labels a blinded pool of 60 dev answers and Cohen's kappa with the judge reaches 0.60. The pool is in `results/dev/judge/`; the labels are pending.
- **CI gate.** Every push and pull request that touches code or data re-runs the frozen retrieval configuration on dev and fails when the summed per-question recall@5 loss against the committed baseline exceeds one question-equivalent (about 2.6 pp on 38 questions). [Pull request #1](https://github.com/Ricko12vPL/rag-eval-aiact/pull/1) deliberately reranks only the Hybrid top 5: unit tests pass, and the `retrieval-gate` check failed with `FAIL: recall@5 loss 3.5000 question-equivalents (limit 1.0)` ([run](https://github.com/Ricko12vPL/rag-eval-aiact/actions/runs/46494582020)). The pull request was closed without merging.
- **Cost control.** Every paid call reserves its worst-case cost in an append-only ledger (`results/cost_ledger.jsonl`) against a 20 USD cap before it is sent. The whole project spent 0.148 USD.

## Limitations

- **This is not legal advice.** Answers can be wrong or incomplete, and the corpus is the text as published on 12 July 2024, without later amendments or guidance.
- **Small test set, wide intervals.** 75 answerable and 25 unanswerable test questions give confidence intervals that are 10-25 pp wide; most differences between configurations are not statistically separated.
- **One author, no independent legal review.** The author wrote the questions, gold units and reference answers. Gold sets are minimal, so a correct answer that also cites a supporting recital is penalised in citation precision.
- **Test exposure.** Claude Code, which drafted the code, read an earlier dev file during question review; 22 of those questions are now in the test split (details in [NOTES.md](NOTES.md)). Every setting was fixed before the test run, which limits but does not remove this risk. After the single run, Claude Code also read test questions and answers to write the error analysis below the results; nothing was changed afterwards.
- **One sample per answer.** The API version used rejects `temperature`, so each answer is a single sample at default sampling; re-running generation can give different answers. The traces store the model name the API reported and the call date.
- **Chunking comparison on one variant only**, by design; the fixed-chunk row also measures the mapping from chunks back to units.
- **Latency** was measured on the CPU of an Apple M5 Max MacBook Pro (the models ran on CPU, not the GPU) while other work ran on the same machine; an earlier version of this README named a 2018 MacBook Pro by mistake (corrected 2026-12-01); the first query of each run includes index construction. Treat the numbers as rough.
- **The gate threshold** was changed from the planned 2 pp to one question-equivalent before any result (deviation log in [PROTOCOL.md](PROTOCOL.md)).

## Use of AI in this project

Claude Code (Anthropic) wrote the code in this repository (source pinning, parser, question validator and statistics, split check, retrieval variants, chunking, metrics, bootstrap, the evaluation loops, generation with the cost ledger, answer metrics, the judge, the CI gate and the report), the first draft of [PROTOCOL.md](PROTOCOL.md), the format examples in `data/questions/examples.jsonl` and drafts of this README. On 2026-11-30 the author reviewed the metric and evaluation code line by line with Claude Code (`metrics.py`, `answer_metrics.py`, `bootstrap.py`, `gate.py`, `judge.py`, `evaluate.py`, `answers.py`); two input checks found in that review (unknown question IDs in generation, incomplete test traces in scoring) were added afterwards and do not change any reported number.

The author wrote the dev and test questions and decided and froze the protocol. The author also chose the model change recorded in the deviation log, and authorised the single test run. Claude Code read an earlier dev file during question review, and 22 of those questions later moved into the test split; details are in [NOTES.md](NOTES.md).

## License

Code: MIT. Corpus: Regulation (EU) 2024/1689, (c) European Union, https://eur-lex.europa.eu/, reused under Commission Decision 2011/833/EU (see [data/NOTICE.md](data/NOTICE.md)).
