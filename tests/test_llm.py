import pytest

from app import llm


class FakeClient:
    def __init__(self, fail_times=0, parts=("Annual ", "leave ", "is 27 days.")):
        self.fail_times = fail_times
        self.parts = parts
        self.calls = 0

    def chat(self, model, messages, options=None, stream=False):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("model still loading")
        if stream:
            return iter({"message": {"content": p}} for p in self.parts)
        return {"message": {"content": "".join(self.parts) + "  "}}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def use(monkeypatch, client):
    monkeypatch.setattr(llm, "_client", lambda: client)
    return client


def test_stream_yields_pieces_in_order(monkeypatch):
    use(monkeypatch, FakeClient())
    assert list(llm.stream([])) == ["Annual ", "leave ", "is 27 days."]


def test_stream_retries_before_first_token(monkeypatch):
    client = use(monkeypatch, FakeClient(fail_times=2))
    assert "".join(llm.stream([])) == "Annual leave is 27 days."
    assert client.calls == 3


def test_stream_gives_up_with_a_clear_error(monkeypatch):
    use(monkeypatch, FakeClient(fail_times=5))
    with pytest.raises(llm.LLMError, match="Could not reach the local model"):
        list(llm.stream([]))


def test_complete_strips_whitespace(monkeypatch):
    use(monkeypatch, FakeClient(fail_times=1))
    assert llm.complete([]) == "Annual leave is 27 days."


def test_empty_stream_yields_nothing(monkeypatch):
    use(monkeypatch, FakeClient(parts=()))
    assert list(llm.stream([])) == []


class BrokenStream(FakeClient):
    def chat(self, model, messages, options=None, stream=False):
        def parts():
            yield {"message": {"content": "Annual "}}
            raise ConnectionResetError("ollama crashed")

        return parts()


def test_failure_mid_answer_raises_llm_error(monkeypatch):
    use(monkeypatch, BrokenStream())
    pieces = []
    with pytest.raises(llm.LLMError, match="part-way"):
        for piece in llm.stream([]):
            pieces.append(piece)
    assert pieces == ["Annual "]
