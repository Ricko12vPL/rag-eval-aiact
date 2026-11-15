# Notes

Decisions made by the author, with date and reasoning. Proposals that are not yet decided are listed separately and stay there until confirmed or changed.

## Decisions

| Date | Decision | Why |
|---|---|---|
| | | |

## Proposed, not yet decided (drafted by Claude Code during the parser build)

1. **Art. 3 is split per definition** (`art-3-1` ... `art-3-68`) plus `art-3-intro`. The same rule, top-level numbered points `(N)` in an article without numbered paragraphs, also splits Art. 108 into six amendment points. Alternative: restrict the split to Art. 3.
2. **Whole-article units.** 17 articles have no numbered paragraphs and are kept whole. Most are short, but `art-66` is about 4,500 characters and `art-16` about 1,600.
3. **Annex granularity.** One unit per top-level point. Sub-points such as Annex VII 3.1-3.4 stay inside their point, which makes `anx-VII-4` about 4,500 characters. Annex II (a list of offences without numbered points) is one unit.
4. **Annex intros are separate units.** There are 13 such units (`*-intro`), some only a heading (56-270 characters). Alternative: merge each intro into the first point that follows it.
5. **Titles are stored apart from text.** Whether retrieval indexes `title + text` is an open item in PROTOCOL.md section 3.
6. **Citation strings.** The `ref` field (`Art. 6(2)`, `Recital 27`, `Annex VIII, Section A, point 3`) is proposed as the citation format the model must use.
7. **Clean-up.** Footnote markers and footnote bodies are removed, and so is the space a removed marker leaves before punctuation.
