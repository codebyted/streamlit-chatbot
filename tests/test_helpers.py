from types import SimpleNamespace

import chromadb

from chatbotv5 import calculate_confidence, chunk_text, clean_text, create_vector_database


def test_chunk_text_uses_overlap_and_stops_at_the_end():
    text = " ".join(f"w{i}" for i in range(2500))

    chunks = chunk_text(text, chunk_size=1000, overlap=200)

    assert [c["word_count"] for c in chunks] == [1000, 1000, 900]
    assert chunks[1]["text"].split()[0] == "w800"


def test_chunk_text_finishes_when_overlap_equals_chunk_size():
    text = " ".join(["w"] * 12)

    chunks = chunk_text(text, chunk_size=10, overlap=10)

    assert len(chunks) == 3


def test_clean_text_removes_symbols_and_extra_spaces():
    assert clean_text("Hello   world! ©2024 (test)") == "Hello world! 2024 test"


def test_calculate_confidence_is_bounded():
    assert calculate_confidence(0) == 100
    assert calculate_confidence(1) == 50
    assert calculate_confidence(2) == 0
    assert calculate_confidence(5) == 0


def test_generate_response_calls_the_chat_api_correctly():
    import httpx
    from openai import OpenAI

    from chatbotv5 import generate_response

    def handler(request):
        return httpx.Response(200, json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "According to page 3, yes."},
                "finish_reason": "stop",
            }],
        })

    client = OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    chunks = [{"text": "Students may live on campus.", "metadata": {"page_estimate": 3}}]

    answer = generate_response("Can I live on campus?", chunks, client, "gpt-4o-mini")

    assert answer == "According to page 3, yes."


class FakeEmbeddings:
    def __init__(self, fail: bool):
        self.fail = fail

    def create(self, input, model):
        if self.fail:
            raise RuntimeError("Incorrect API key provided")
        return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0, float(len(t)), 0.5]) for t in input])


class FakeClient:
    def __init__(self, fail: bool = False):
        self.embeddings = FakeEmbeddings(fail)


def make_chunks(n_words: int):
    return chunk_text(" ".join(f"w{i}" for i in range(n_words)), chunk_size=100, overlap=0)


def test_failed_embeddings_leave_no_index_behind(tmp_path):
    _, collection = create_vector_database(
        make_chunks(300), FakeClient(fail=True), "text-embedding-3-small", "session-a",
        persist_dir=str(tmp_path),
    )

    assert collection is None  # the app used to report "Index built successfully!"
    assert len(chromadb.PersistentClient(path=str(tmp_path)).list_collections()) == 0


def test_a_new_session_does_not_replace_another_sessions_index(tmp_path):
    _, first = create_vector_database(
        make_chunks(200), FakeClient(), "text-embedding-3-small", "session-a",
        persist_dir=str(tmp_path),
    )
    create_vector_database(
        make_chunks(300), FakeClient(), "text-embedding-3-small", "session-b",
        persist_dir=str(tmp_path),
    )

    assert first.count() == 2
