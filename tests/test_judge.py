"""Judge pool, label parsing, kappa and the section 7 gate, with a fake client (no API calls)."""

import pytest

from rag_eval_aiact import generate as g
from rag_eval_aiact import judge
from rag_eval_aiact.questions import Question

F, U = judge.FAITHFUL, judge.UNFAITHFUL


def _q(n, answerable=True):
    return Question(
        id=f"dev-{n:03d}",
        question="A question that is long enough?",
        answerable=answerable,
        gold_units=("art-4",) if answerable else (),
        answer="a" if answerable else None,
    )


def test_pool_is_first_15_answerable_ids_times_four_unit_configs_shuffled_with_seed_0():
    questions = [_q(1, answerable=False)] + [_q(n) for n in range(2, 30)]
    pairs = judge.pool_pairs(questions)
    assert len(pairs) == 60 and len(set(pairs)) == 60
    assert {q for _, q in pairs} == {f"dev-{n:03d}" for n in range(2, 17)}
    assert {c for c, _ in pairs} == {"bm25/units", "dense/units", "hybrid/units", "rerank/units"}
    assert pairs == judge.pool_pairs(questions)  # deterministic
    unshuffled = [(c, f"dev-{n:03d}") for c in judge.rankings.UNIT_CONFIGS for n in range(2, 17)]
    assert pairs != unshuffled and sorted(pairs) == sorted(unshuffled)


def test_only_an_exact_label_is_valid():
    assert judge.parse_label(" FAITHFUL\n") == F
    assert judge.parse_label("UNFAITHFUL") == U
    assert judge.parse_label("faithful") is None
    assert judge.parse_label("FAITHFUL. The answer cites Art. 4.") is None


def test_kappa_matches_a_hand_computed_value():
    human = [F, F, F, U, U, F, F, U, F, F]
    model = [F, F, U, U, F, F, F, U, F, F]
    # observed 8/10; chance 0.7*0.7 + 0.3*0.3 = 0.58; kappa = 0.22 / 0.42
    assert judge.cohen_kappa(human, model) == pytest.approx(0.22 / 0.42)


def test_kappa_is_undefined_when_both_raters_use_one_class():
    assert judge.cohen_kappa([F, F], [F, F]) is None


def test_gate_needs_both_human_classes_valid_labels_and_kappa_060():
    human = [F, F, U, U]
    assert judge.gate(human, [F, F, U, U])["passed"]
    assert judge.gate(human, [F, F, U, U])["confusion_human_by_judge"] == {F: {F: 2, U: 0}, U: {F: 0, U: 2}}
    assert not judge.gate(human, [F, F, U, None])["passed"]
    assert not judge.gate(human, [F, U, F, U])["passed"]  # kappa 0
    assert not judge.gate([F, F, F, F], [F, F, F, F])["passed"]  # one human class, kappa undefined


def test_judge_sends_its_own_prompt_and_reuses_identical_requests(tmp_path):
    sent = []

    def fake(system, user):
        sent.append((system, user))
        return g.Completion(" FAITHFUL ", "end_turn", 50, 2, f"msg_{len(sent)}")

    context = [{"reference": "Art. 4", "text": "four"}]
    items = [
        {"item": "item-01", "question": "Q?", "context": context, "answer": "A [Art. 4]."},
        {"item": "item-02", "question": "Q?", "context": context, "answer": "A [Art. 4]."},
    ]
    out = tmp_path / "labels.jsonl"
    ledger = g.Ledger(tmp_path / "ledger.jsonl")
    rows = judge.judge_items(items, fake, ledger, out)
    assert len(sent) == 1 and sent[0][0] == judge.JUDGE_SYSTEM
    assert sent[0][1].endswith("Text: four\n\nAnswer:\nA [Art. 4].")
    assert [r["item"] for r in rows] == ["item-01", "item-02"] and {r["label"] for r in rows} == {F}
    again = judge.judge_items(items, fake, ledger, out)  # resumed: nothing new is paid
    assert len(sent) == 1 and [r["item"] for r in again] == ["item-01", "item-02"]


def test_human_labels_must_be_complete(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("item,label\nitem-01,faithful\nitem-02,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="item-02"):
        judge.read_human_labels(path)
    path.write_text("item,label\nitem-01,faithful\nitem-02,UNFAITHFUL\n", encoding="utf-8")
    assert judge.read_human_labels(path) == {"item-01": F, "item-02": U}


def test_resumed_run_keeps_each_items_own_identity_for_a_reused_judgement(tmp_path):
    calls = []

    def fake(system, user):
        calls.append(user)
        return g.Completion("UNFAITHFUL", "end_turn", 50, 2, "msg_1")

    context = [{"reference": "Art. 4", "text": "four"}]
    first = {"item": "item-01", "question": "Q?", "context": context, "answer": "A."}
    second = {"item": "item-02", "question": "Q?", "context": context, "answer": "A."}
    out = tmp_path / "labels.jsonl"
    ledger = g.Ledger(tmp_path / "ledger.jsonl")
    judge.judge_items([first], fake, ledger, out)  # interrupted after the first item
    rows = judge.judge_items([first, second], fake, ledger, out)
    assert len(calls) == 1
    assert [r["item"] for r in rows] == ["item-01", "item-02"]
    assert [r["item"] for r in judge.rankings.read(out)] == ["item-01", "item-02"]
