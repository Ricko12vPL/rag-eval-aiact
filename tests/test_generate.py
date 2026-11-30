"""Prompt, request keys and the cost ledger, with a fake client (no API calls)."""

import pytest

from rag_eval_aiact import generate as g


def _completion(text="An answer [Art. 4].", input_tokens=100, output_tokens=10):
    return g.Completion(text, "end_turn", input_tokens, output_tokens, "resp_1")


def test_user_message_has_question_then_records_in_order():
    text = g.user_message("What is X?", [g.Record("Art. 4", "first"), g.Record("Art. 6(2)", "second")])
    assert text.startswith("Question: What is X?\n\nContext records:")
    assert text.index("Reference: Art. 4\nText: first") < text.index("Reference: Art. 6(2)\nText: second")


def test_system_prompt_is_the_protocol_text():
    assert g.SYSTEM.startswith("Answer the question using only the supplied context.")
    assert g.SYSTEM.endswith("output exactly NOT_IN_DOCUMENT and nothing else.")


def test_request_key_depends_on_the_prompt():
    assert g.request_key("s", "u") == g.request_key("s", "u")
    assert g.request_key("s", "u") != g.request_key("s", "u2")


def test_worst_case_bounds_billed_cost():
    user = "Question: q\n\nContext records:\n\n" + "word " * 200
    tokens_at_most_bytes = len(g.SYSTEM.encode()) + len(user.encode())
    worst = g.worst_case_usd(g.SYSTEM, user)
    assert worst >= g.billed_usd(_completion(input_tokens=tokens_at_most_bytes, output_tokens=512))


def test_ledger_settles_reservations_and_keeps_failed_ones(tmp_path):
    ledger = g.Ledger(tmp_path / "ledger.jsonl", budget=1.0)
    first = ledger.reserve("a", 0.4)
    ledger.settle(first, 0.1)
    ledger.reserve("b", 0.3)  # never settled: the call failed, its charge is uncertain
    assert ledger.committed() == pytest.approx(0.4)
    with pytest.raises(g.BudgetExceeded):
        ledger.reserve("c", 0.7)


def test_answer_reuses_identical_requests_without_paying(tmp_path):
    ledger = g.Ledger(tmp_path / "ledger.jsonl")
    calls = []

    def fake(system, user):
        calls.append(user)
        return _completion()

    done: dict = {}
    first = g.answer("same prompt", fake, ledger, done)
    done[first["key"]] = first
    second = g.answer("same prompt", fake, ledger, done)
    assert len(calls) == 1
    assert second == first
    assert ledger.committed() == pytest.approx(first["usd"])


def test_failed_call_leaves_reservation(tmp_path):
    ledger = g.Ledger(tmp_path / "ledger.jsonl")

    def broken(system, user):
        raise TimeoutError

    with pytest.raises(TimeoutError):
        g.answer("prompt", broken, ledger, {})
    assert ledger.committed() == pytest.approx(g.worst_case_usd(g.SYSTEM, "prompt"))


def test_prompts_over_100k_tokens_use_the_higher_rates():
    assert g.usd(100_000, 0) == pytest.approx(100_000 * g.USD_PER_INPUT_TOKEN)
    assert g.usd(100_001, 10) == pytest.approx(
        100_001 * g.USD_PER_INPUT_TOKEN_LONG + 10 * g.USD_PER_OUTPUT_TOKEN_LONG
    )


def test_billed_cost_above_the_reservation_stops_generation(tmp_path):
    ledger = g.Ledger(tmp_path / "ledger.jsonl")

    def overbilled(system, user):
        return _completion(input_tokens=10_000_000)

    with pytest.raises(RuntimeError, match="exceeds"):
        g.answer("prompt", overbilled, ledger, {})
    assert ledger.committed() == pytest.approx(g.billed_usd(_completion(input_tokens=10_000_000)))


def test_anthropic_complete_needs_a_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        g.anthropic_complete("s", "u")


def test_anthropic_complete_sends_the_protocol_parameters_and_joins_text(monkeypatch):
    import types

    import anthropic

    sent = {}

    def block(kind, text=""):
        return types.SimpleNamespace(type=kind, text=text)

    class FakeMessages:
        def create(self, **kwargs):
            sent.update(kwargs)
            usage = types.SimpleNamespace(
                input_tokens=90, cache_creation_input_tokens=None, cache_read_input_tokens=10, output_tokens=7
            )
            content = [block("thinking"), block("text", "An answer "), block("text", "[Art. 4].")]
            return types.SimpleNamespace(
                content=content, usage=usage, stop_reason="end_turn", id="msg_1", model="claude-haiku-5-5"
            )

    class FakeClient:
        def __init__(self, **kwargs):
            sent["client"] = kwargs
            self.messages = FakeMessages()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    completion = g.anthropic_complete("sys", "user text")
    assert sent["client"] == {"max_retries": 0, "timeout": 120}
    assert sent["model"] == g.MODEL and sent["system"] == "sys"
    assert sent["messages"] == [{"role": "user", "content": "user text"}]
    assert {k: sent[k] for k in g.PARAMETERS} == g.PARAMETERS
    assert "temperature" not in sent
    assert completion == g.Completion("An answer [Art. 4].", "end_turn", 100, 7, "msg_1", "claude-haiku-5-5")
