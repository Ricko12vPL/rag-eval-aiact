# Notes

Decisions at protocol freeze, 2026-11-15. The parser and pinned corpus remain unchanged.

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11-15 | Accept the seven parser proposals below | Preserve stable legal targets and the pinned corpus; document granularity limitations rather than silently alter gold meanings. |

## Seven resolved parser proposals

1. **Art. 3 and Art. 108: accept the same structural rule.** Keep 68 definition units and six amendment-point units, plus the two article introductions. This gives precise targets without an article-specific exception. The Art. 108 points are amendments, not definitions or numbered paragraphs.
2. **Whole-article units: accept all 17.** Articles without numbered paragraphs remain whole, including the longer Articles 16 and 66. Long units are a limitation; the fixed-window ablation measures another granularity without changing the pinned legal units.
3. **Annex granularity: accept top-level points.** Sub-points remain within their parent point; Annex II remains one unit. This preserves context and references, at the cost of long units such as Annex VII point 4.
4. **Annex introductions: accept 13 separate units.** Do not merge introductions into the first point. Index them normally, but heading-only introductions are not gold unless their text is required to answer the question. Short intro units may affect retrieval.
5. **Titles: keep separate and index text only.** Apply this consistently to both chunking strategies. Titles remain metadata; references accompany generation evidence. This avoids different title repetition between the two strategies.
6. **Citation strings: accept exact ref values in square brackets.** Whole-article references do not expand to paragraphs. They receive credit only when matching an existing whole-article gold unit. Intro references match only the intro. Deduplicate repeated citations; invalid references count as incorrect.
7. **Cleanup: accept footnote and marker removal.** Also remove the space left before punctuation. Answers must be supported by retained body text; instruments mentioned in footnotes are not themselves part of the corpus. Any future cleanup change requires an explicit new corpus pin.

## Question provenance and limitations

The English questions and short answers paraphrase the original 12 July 2024 OJ PDF, accessed through the [OPI library copy](https://library.opi.gr/wp-content/uploads/1689_2024_EN.pdf) when EUR-Lex PDF access encountered a browser challenge. Gold labels use the existing structural mapping. Examples, the unit inventory and some parsed passages were inspected before drafting, so strict blindness to parser output cannot be claimed. This departure from the draft method is recorded before any evaluation. The questions have not undergone independent human validation. Schema validation does not establish legal answer correctness.

The splits contain 50 dev questions (12 unanswerable) and 100 test questions (25 unanswerable), with four multi-unit questions in each. The test is concentrated on definitions; neither split uniformly covers the Regulation. No gold label refers to an annex or recital in this pilot. Semantic topic overlap can remain despite passing the lexical duplicate check. These limitations must accompany future results.

## Protocol choices

PROTOCOL.md resolves all former open items and defaults: text-only retrieval; unstemmed lowercase BM25 without stopwords; pinned BGE-M3 and reranker revisions; RRF 60 with depth 100 and reranking depth 50; 256-token windows with overlap 32; fractional unit recall; dev selection within 1 percentage point followed by MRR; five context items; dated GPT-5.4 mini; exact abstention; optional human-gated judge at kappa 0.60; 10,000 bootstrap resamples with seed 0; revision-keyed CI cache; USD 20 evaluation API cap. Future retrieval and generation implementation is outside this freeze task.

All seven parser proposals are resolved. No retrieval or answer metric has been computed, and the test loader has not been unsealed.
