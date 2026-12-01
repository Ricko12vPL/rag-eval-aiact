# Notes

Decisions at protocol freeze, 2026-11-15. The parser and pinned corpus remain unchanged.

## Decisions

| Date | Decision | Why |
|---|---|---|
| 2026-11-15 | Accept the seven parser proposals below | Preserve stable legal targets and the pinned corpus; document granularity limitations rather than silently alter gold meanings. |
| 2026-11-30 | Use Claude Haiku 5.5 for generation and the judge instead of GPT-5.4 mini | Pay for API access through an Anthropic account; recorded as a protocol amendment before any answer. |
| 2026-11-30 | Run the single test run and the public blocked-PR demonstration | Explicit instruction to complete the remaining Day 3 steps. |
| 2026-12-01 | Correct the machine name in the README and report header: Apple M5 Max, not a 2018 MacBook Pro | The earlier text was wrong; latency was measured on this machine's CPU. Wording only: the torch pin, all numbers and the test run are unchanged. |

## Seven resolved parser proposals

1. **Art. 3 and Art. 108: accept the same structural rule.** Keep 68 definition units and six amendment-point units, plus the two article introductions. This gives precise targets without an article-specific exception. The Art. 108 points are amendments, not definitions or numbered paragraphs.
2. **Whole-article units: accept all 17.** Articles without numbered paragraphs remain whole, including the longer Articles 16 and 66. Long units are a limitation; the fixed-window ablation measures another granularity without changing the pinned legal units.
3. **Annex granularity: accept top-level points.** Sub-points remain within their parent point; Annex II remains one unit. This preserves context and references, at the cost of long units such as Annex VII point 4.
4. **Annex introductions: accept 13 separate units.** Do not merge introductions into the first point. Index them normally, but heading-only introductions are not gold unless their text is required to answer the question. Short intro units may affect retrieval.
5. **Titles: keep separate and index text only.** Apply this consistently to both chunking strategies. Titles remain metadata; references accompany generation evidence. This avoids different title repetition between the two strategies.
6. **Citation strings: accept exact ref values in square brackets.** Whole-article references do not expand to paragraphs. They receive credit only when matching an existing whole-article gold unit. Intro references match only the intro. Deduplicate repeated citations; invalid references count as incorrect.
7. **Cleanup: accept footnote and marker removal.** Also remove the space left before punctuation. Answers must be supported by retained body text; instruments mentioned in footnotes are not themselves part of the corpus. Any future cleanup change requires an explicit new corpus pin.

## Question provenance and limitations

The English questions and short answers paraphrase the original 12 July 2024 OJ PDF, accessed through the [OPI library copy](https://library.opi.gr/wp-content/uploads/1689_2024_EN.pdf) when EUR-Lex PDF access encountered a browser challenge. Gold labels use the existing structural mapping. The quality revision checked evidence and missing-answer candidates against the pinned corpus. Strict blindness to parser output cannot be claimed. Full independent legal validation remains outstanding; schema validation does not establish legal answer correctness.

The revised splits contain 50 dev questions (12 unanswerable) and 100 test questions (25 unanswerable). Multi-unit counts are 9 and 17, of which 6 and 10 cross articles or include annexes. Annex evidence occurs in 5 dev and 9 test questions; recital evidence occurs in 2 and 6. Test reaches Article 113 and dev Article 101. Definitions account for 5/49 dev gold references and 7/94 test gold references. Mean question-token overlap with concatenated gold text is 0.432 dev and 0.468 test, using lowercase Unicode word-token sets and intersection divided by question-token count. This is descriptive corpus overlap, not retrieval performance. Semantic topic overlap and ambiguity of legal interpretation remain limitations: 8 gold units occur in both splits, and 4 test questions have exactly the gold set of a dev question (`make stats`); these are kept and disclosed rather than replaced.

The shared topic quotas and evidence-type sub-strata in PROTOCOL.md control distribution before a deterministic seed-0 allocation. An initial topic-only allocation did not reach the requested 15% multi-unit minimum in dev, so evidence-type quotas were added; the seed was not changed and no retrieval or generation was run. There are only three out-of-domain abstention controls. The other 34 unanswerables request absent technical implementation details, national specifics or post-publication events. Related provisions were searched for terms and concepts such as watermarks, templates, standards, national authorities, logs, reports, energy measurement and review dates. A statement that a template will be developed or a review will occur is not the requested template's contents or the review's findings.

## Protocol choices

PROTOCOL.md resolves all former open items and defaults: text-only retrieval; unstemmed lowercase BM25 without stopwords; pinned BGE-M3 and reranker revisions; RRF 60 with depth 100 and reranking depth 50; 256-token windows with overlap 32; fractional unit recall; dev selection within 3 percentage points followed by MRR; a CI gate on loss greater than one question-equivalent; five context items; dated GPT-5.4 mini; exact abstention; optional human-gated judge at kappa 0.60; 10,000 bootstrap resamples with seed 0; revision-keyed CI cache; USD 20 evaluation API cap. Future retrieval and generation implementation is outside this freeze task.

All seven parser proposals are resolved. No retrieval or answer metric has been computed, and the test loader has not been unsealed.

## Split reconstruction metadata

Only identifiers are listed here; question texts remain in their split files. Reconstruct the combined pool using these memberships, then apply the sorting, evidence-type classification and PRNG procedure in PROTOCOL.md. A cross-unit item spans different article numbers or includes an annex; multiple paragraphs or points within one article form the same-article stratum.

| Topic | Dev IDs | Test IDs |
|---|---|---|
| Articles 1–4 | dev-005, dev-006, dev-029, dev-031, dev-037, dev-044 | test-005, test-027, test-039, test-044, test-051, test-056, test-059, test-080, test-081, test-096, test-098, test-099 |
| Article 5 | dev-023, dev-027, dev-038 | test-010, test-035, test-041, test-065, test-073, test-088 |
| Classification / Annexes I and III | dev-003, dev-004, dev-017, dev-019, dev-045, dev-046 | test-003, test-012, test-048, test-054, test-058, test-061, test-064, test-076, test-084, test-091, test-094 |
| Articles 8–49 | dev-007, dev-010, dev-013, dev-015, dev-020, dev-030, dev-032, dev-040 | test-015, test-018, test-021, test-023, test-028, test-037, test-049, test-067, test-071, test-082, test-083, test-090, test-093, test-095, test-100 |
| Articles 50–56 | dev-014, dev-022, dev-025, dev-039, dev-049 | test-001, test-017, test-019, test-022, test-034, test-038, test-040, test-078, test-085 |
| Articles 57–94 | dev-009, dev-011, dev-024, dev-035 | test-007, test-042, test-045, test-046, test-062, test-066, test-086, test-092 |
| Articles 95–113 | dev-021, dev-042, dev-043, dev-050 | test-030, test-036, test-043, test-050, test-057, test-074, test-077, test-089 |
| Recitals | dev-028, dev-048 | test-009, test-013, test-020, test-053, test-055, test-072 |

| Unanswerable stratum | Dev IDs | Test IDs |
|---|---|---|
| Standards, templates and codes | dev-033, dev-034, dev-041, dev-047 | test-004, test-011, test-014, test-024, test-033, test-052, test-087, test-097 |
| National details | dev-008, dev-016, dev-018, dev-026 | test-002, test-006, test-016, test-031, test-047, test-068, test-079 |
| Later events | dev-001, dev-002, dev-012 | test-026, test-029, test-032, test-060, test-063, test-069, test-070, test-075 |
| Out-of-domain controls | dev-036 | test-008, test-025 |

## Exposure of test questions to Claude Code

Claude Code, which drafts the retrieval and evaluation code, read the earlier dev file in full during the question-quality review (local commit `642d1c4`). After re-allocation, 22 of those questions are in the current test split (21 verbatim). Claude Code has not read the current test file; it has seen only aggregate statistics (`make stats`) and match flags (`make split-check`). The risk is limited because every retrieval and generation setting is fixed in PROTOCOL.md before any metric, but the exposure is disclosed with the results.

On 2026-11-30, after the single test run had finished and its outputs were written, Claude Code read individual test questions and answers to write the README error analysis. No setting, prompt or metric was changed afterwards.

The split allocation was verified on 2026-11-15: `make split-check` reproduces the membership and ID order of both files from the seed-0 procedure.
