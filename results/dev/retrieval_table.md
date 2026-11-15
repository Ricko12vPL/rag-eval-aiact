Dev split, 38 answerable questions; 95% bootstrap intervals.

| Retrieval | Chunking | recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| bm25 | legal units | 0.614 [0.474, 0.750] | 0.525 [0.389, 0.660] | 0.522 [0.402, 0.644] |
| dense | legal units | 0.785 [0.658, 0.904] | 0.681 [0.557, 0.802] | 0.719 [0.610, 0.825] |
| hybrid | legal units | 0.772 [0.654, 0.882] | 0.658 [0.537, 0.778] | 0.669 [0.564, 0.771] |
| rerank | legal units | 0.864 [0.759, 0.952] | 0.708 [0.599, 0.814] | 0.742 [0.650, 0.830] |
| rerank | fixed 256/32 | 0.693 [0.553, 0.825] | 0.434 [0.335, 0.539] | 0.522 [0.435, 0.612] |

Selected by the section 5 rule: rerank.

Paired recall@5 differences:
- dense - bm25: 0.171 [-0.013, 0.355]
- hybrid - bm25: 0.158 [0.053, 0.276]
- rerank - bm25: 0.250 [0.105, 0.395]
- rerank units - fixed: 0.171 [0.013, 0.329]
