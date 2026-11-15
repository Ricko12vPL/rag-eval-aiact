# Data notice

## Corpus

`data/raw/aiact_en.xhtml` is the English text of Regulation (EU) 2024/1689 of the European Parliament and of the Council of 13 June 2024 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act), OJ L, 2024/1689, 12.7.2024, ELI: http://data.europa.eu/eli/reg/2024/1689/oj.

- Source: Publications Office of the European Union, Cellar manifestation `dc8116a1-3fe6-11ef-865a-01aa75ed71a1.0006.03`, URL https://publications.europa.eu/resource/cellar/dc8116a1-3fe6-11ef-865a-01aa75ed71a1.0006.03/DOC_1
- Retrieved: 2026-11-15
- SHA-256: `8f0b656302f9864cc87e040c371f209a9d65ae1a6cecc25ca5eb737e872d721a`
- Copyright: (c) European Union, https://eur-lex.europa.eu/, 1998-2026
- Reuse: permitted, including commercially, with acknowledgement of the source, under Commission Decision 2011/833/EU on the reuse of Commission documents (see the EUR-Lex legal notice, https://eur-lex.europa.eu/content/legal-notice/legal-notice.html).
- Only the Official Journal text is authentic. This copy and everything derived from it are for research use and are not legal advice.

`data/processed/units.jsonl` is derived from that file by `src/rag_eval_aiact/parse.py`. The same reuse terms and attribution apply.

## Questions

`data/questions/dev.jsonl` and `data/questions/test.jsonl` are written by the repository author. `data/questions/examples.jsonl` holds three format examples drafted with Claude Code; they are excluded from every metric. All question files are released under the MIT license with the code.
