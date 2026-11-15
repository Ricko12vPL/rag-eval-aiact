# Evaluation protocol

**Status: DRAFT.** The protocol is frozen by a commit titled `docs: freeze protocol`, made before any retrieval or answer metric is computed. Every item marked **OPEN** must be decided by then. Values marked *(proposed)* are defaults drafted by Claude Code; the author confirms or changes each one before the freeze. Any change made after the freeze goes in the deviation log at the end, with its date and reason.

## 1. Corpus

- **Source.** Regulation (EU) 2024/1689, English XHTML, Cellar manifestation `dc8116a1-3fe6-11ef-865a-01aa75ed71a1.0006.03`, SHA-256 `8f0b656302f9864cc87e040c371f209a9d65ae1a6cecc25ca5eb737e872d721a`. Details are in `data/NOTICE.md`.
- **Units.** Units are produced by `src/rag_eval_aiact/parse.py`, which yields 894 units:
  - 500 article paragraphs;
  - 74 numbered points (68 Art. 3 definitions and 6 points of Art. 108);
  - 2 article lead-ins;
  - 17 whole articles;
  - 180 recitals;
  - 121 annex units.

  The unit ID is the retrieval target and the gold label.
- **Tests.** Parser tests guarantee the counts (113 articles, 180 recitals, 13 annexes), unique IDs, no empty units and full text coverage.

## 2. Question set

- **Size and splits.** 150 questions written by the author: 50 dev and 100 test.
- **Unanswerable items.** About 25% of each split (target 0.25, tolerance ± 0.05 *(proposed)*, enforced by `questions validate --final`) cannot be answered from the Regulation. They are used to measure abstention.
- **How questions are written.** Each question is written from the official PDF, in the author's own words, without looking at the parsed units. Some answerable questions require two or more units.
- **Gold units.** For an answerable question, the gold units are the minimal set of units needed to answer it fully. Each answerable question also has a short reference answer.
- **Validation.** The schema and its checks are in `src/rag_eval_aiact/questions.py`. `make questions` must pass, and so must `questions validate --final`.
- **Test seal.** The test split is sealed by its hash, which is recorded here at freeze:
  - `data/questions/test.jsonl` SHA-256: `<recorded at freeze>`.
  - The same hash is pinned in `config.TEST_SHA256`. The evaluation code refuses to load the test split unless `RAG_EVAL_UNSEAL_TEST=1` is set and the file still matches the pinned hash.
- **Duplicates.** `make questions` rejects a question that repeats, or nearly repeats, another one in dev, test or the examples file. A near repeat means token-set Jaccard of at least 0.8 after normalisation *(proposed)*.
- **Units pin.** `data/processed/units.jsonl` is pinned by SHA-256 in `config.UNITS_SHA256`, so the meaning of a gold unit ID cannot change silently.
- **OPEN:** whether a question may have gold units of different kinds, e.g. an article paragraph together with the recital that explains it. If yes, does retrieving only the article count as a partial hit?

## 3. Retrieval variants

All variants retrieve units and return a ranked list of unit IDs.

| Variant | Definition |
|---|---|
| BM25 | `bm25s`, **OPEN:** tokenisation (lowercase, stopwords, stemming) |
| Dense | **OPEN:** embedding model (starting point `BAAI/bge-m3`), cosine similarity, exact search with NumPy |
| Hybrid | Reciprocal Rank Fusion of BM25 and Dense, k = 60 *(proposed)*, each list cut at **OPEN** depth |
| Hybrid + reranker | Hybrid top **OPEN** (e.g. 50) re-scored by a cross-encoder, **OPEN:** model (starting point `BAAI/bge-reranker-v2-m3`) |

- **OPEN:** whether the indexed text is `text` alone or `title + text`.
- Model names are pinned to exact revisions (Hugging Face commit hashes) at freeze.

## 4. Chunking ablation

- **Legal units.** Each unit is one retrievable item.
- **Fixed-length chunks.** The concatenated unit texts, in document order, are cut into **OPEN** tokens (e.g. 256) with **OPEN** overlap (e.g. 32).
  - A retrieved chunk is mapped to the gold units it overlaps. **OPEN:** the minimum overlap that counts (any character, or e.g. 50% of the unit).
  - When several chunks map to the same unit, the unit is ranked at its best chunk's position.
- The chunking ablation runs on the best retrieval variant from section 5 only.

## 5. Retrieval metrics and selection

- **Scope.** Metrics are computed on answerable questions only, at unit level, after deduplication.
- **recall@5.** The fraction of a question's gold units that appear in the top 5 results, averaged over questions *(proposed; the alternative is a hit when at least one gold unit is in the top 5)*.
- **MRR@10.** The reciprocal rank of the first gold unit within the top 10 (0 if none), averaged.
- **nDCG@10.** Binary relevance (1 for a gold unit, 0 otherwise), log2 discount, normalised by the ideal ranking for that question.
- **Selection rule.** The best variant is the one with the highest dev recall@5. Ties within 1 pp are broken by MRR@10 *(proposed)*. The selected configuration is frozen before the test run.

## 6. Generation and answer metrics

- **Model.** **OPEN:** the LLM, pinned to a dated model ID, with temperature 0 *(proposed)* and the top **OPEN** retrieved units in the prompt.
- **Citations.** Citations use the unit `ref` field in square brackets, for example `[Art. 6(2)]`, `[Art. 3(1)]`, `[Recital 27]` and `[Annex III, point 1]`.
  - A citation that matches no unit counts as wrong.
  - **OPEN:** whether citing a whole article (`[Art. 6]`) earns credit for its paragraphs.
- **Abstention.** When the context does not contain the answer, the model must answer with the exact string `NOT_IN_DOCUMENT` *(proposed)*.

| Metric | Definition |
|---|---|
| Citation precision | Cited units that are gold, divided by all cited units. Macro-averaged over answerable questions; a question with no citations counts as precision 0 *(proposed)*. |
| Citation recall | Gold units cited, divided by all gold units. Macro-averaged over answerable questions. |
| Abstention accuracy | Share of unanswerable questions answered `NOT_IN_DOCUMENT`. |
| False abstention rate | Share of answerable questions answered `NOT_IN_DOCUMENT`. |

## 7. LLM judge for faithfulness (optional, gated)

- The author hand-rates 60 answers as faithful or unfaithful **before** looking at the judge's labels.
- **OPEN:** where the 60 answers come from. Dev has only about 37 answerable questions, so the options are answers from several retrieval variants on dev, or a separate pool of extra questions that is never used for tuning or testing.
- The judge enters the main results table only if Cohen's kappa against the hand labels is at least **OPEN** (e.g. 0.6). A confusion matrix is reported either way.

## 8. Uncertainty and comparisons

- **Single metrics.** 95% percentile bootstrap over questions: 10,000 resamples, seed 0 *(proposed)*. For proportions (abstention accuracy, false abstention), the 95% Wilson interval is used.
- **Comparisons between variants.** Paired bootstrap over the same questions, reporting the difference with its 95% CI. A difference is called a difference only if the CI excludes 0.
- **Expected width.** With about 75 answerable test questions the intervals will be wide. The README says so.

## 9. Test run

- The test split is run once, for all variants in sections 3-6 together, after the freeze and after dev selection.
- The command, the commit hash and the raw outputs (JSONL traces) are committed with the results.
- A failed or interrupted run is restarted only for infrastructure errors (e.g. API timeouts), never because of the numbers. Every restart is logged below.

## 10. CI gate

- CI runs retrieval evaluation on the dev split for the frozen configuration.
- It fails when recall@5 drops by more than 2 pp against the baseline stored in the repository.
- **OPEN:** how the dense model is cached in CI (download on each run versus a cache keyed by model revision).

## 11. Cost

- API cost is measured on 10 dev questions before any full run.
- Hard cap for the whole project: **OPEN** USD (10-20). The run stops when the cap is reached.

## Deviation log

| Date | Section | Change | Reason |
|---|---|---|---|
| | | | |
