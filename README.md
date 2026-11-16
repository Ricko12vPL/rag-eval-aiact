# rag-eval-aiact

Retrieval-augmented question answering over the EU AI Act (Regulation (EU) 2024/1689), built around an evaluation harness: a hand-written question set with gold legal units, separate retrieval and answer metrics, an ablation table, and a CI gate that blocks retrieval regressions.

**Status: work in progress.** No results yet. The evaluation protocol is in [PROTOCOL.md](PROTOCOL.md) and is frozen before any result is computed.

## Results

Filled in after the single run on the sealed test set.

| Retrieval | Chunking | recall@5 (95% CI) | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| BM25 | legal units | `<...>` | `<...>` | `<...>` |
| Dense | legal units | `<...>` | `<...>` | `<...>` |
| Hybrid (RRF) | legal units | `<...>` | `<...>` | `<...>` |
| Hybrid + reranker | legal units | `<...>` | `<...>` | `<...>` |
| best variant | fixed-length | `<...>` | `<...>` | `<...>` |

## Reproduce

```bash
make setup   # install pinned dependencies with uv
make data    # verify the pinned source file and rebuild data/processed/units.jsonl
make test    # unit tests
```

## Method

- **Corpus.** The English XHTML of Regulation (EU) 2024/1689, pinned to one Publications Office manifestation and verified by SHA-256 (see [data/NOTICE.md](data/NOTICE.md)).
- **Units.** The parser splits the text into legal units with stable IDs:

  | Unit | ID |
  |---|---|
  | Article paragraph | `art-6-1` |
  | Definition in Art. 3 | `art-3-12` |
  | Article without numbered paragraphs | `art-4` |
  | Recital | `rct-27` |
  | Annex point | `anx-III-1`, `anx-VIII-A-3` |

  Tests check the counts (113 articles, 180 recitals, 13 annexes), ID uniqueness, and that the alphanumeric characters of each article, recital and annex body add up exactly across its units, so no text is dropped or duplicated. Footnotes and titles are excluded from this count.
- **Questions.** Questions are hand-written from the official text, in the author's own words. A held-out test split is sealed by hash.
- **Retrieval, generation and metrics.** See [PROTOCOL.md](PROTOCOL.md).

## Limitations

- This is not legal advice.
- `<...>`

## Use of AI in this project

Current state: the code so far (source pinning, parser, question validator, statistics and split check, retrieval variants, chunking, metrics, bootstrap, the dev evaluation loop, generation with the cost ledger, answer metrics, the CI gate and the report) and the first draft of [PROTOCOL.md](PROTOCOL.md) were written by Claude Code (Anthropic) and are awaiting the author's line-by-line review. The format examples in `data/questions/examples.jsonl` were also written by Claude Code. The dev and test questions were written by the author, who also decided and froze the protocol. During a quality review Claude Code read an earlier dev file, 22 of whose questions later moved into the test split; details in [NOTES.md](NOTES.md).

Planned split of work:
- The dev and test questions are written by the author.
- The protocol is decided and frozen by the author.
- The metric code and the evaluation loop are written by the author or reviewed line by line.
- Decisions are recorded in [NOTES.md](NOTES.md).

This section is updated as the project progresses.

## License

Code: MIT. Corpus: Regulation (EU) 2024/1689, (c) European Union, https://eur-lex.europa.eu/, reused under Commission Decision 2011/833/EU (see [data/NOTICE.md](data/NOTICE.md)).
