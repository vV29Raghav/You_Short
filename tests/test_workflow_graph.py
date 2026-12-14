import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

import workflow


RETRY_CASES = [
    ("429_str", RuntimeError("429 Too Many Requests"), True),
    ("resource_exhausted_str", RuntimeError("RESOURCE_EXHAUSTED quota"), True),
    ("connection_error", ConnectionError("reset by peer"), True),
    ("broken_pipe", BrokenPipeError("pipe broken"), True),
    ("connection_refused", ConnectionRefusedError("refused"), True),
    ("http_429", httpx.HTTPStatusError("429", request=httpx.Request("GET", "https://x"), response=httpx.Response(429, request=httpx.Request("GET", "https://x"))), True),
    ("http_500", httpx.HTTPStatusError("500", request=httpx.Request("GET", "https://x"), response=httpx.Response(500, request=httpx.Request("GET", "https://x"))), True),
    ("http_502", httpx.HTTPStatusError("502", request=httpx.Request("GET", "https://x"), response=httpx.Response(502, request=httpx.Request("GET", "https://x"))), True),
    ("http_503", httpx.HTTPStatusError("503", request=httpx.Request("GET", "https://x"), response=httpx.Response(503, request=httpx.Request("GET", "https://x"))), True),
    ("http_504", httpx.HTTPStatusError("504", request=httpx.Request("GET", "https://x"), response=httpx.Response(504, request=httpx.Request("GET", "https://x"))), True),
    ("http_400", httpx.HTTPStatusError("400", request=httpx.Request("GET", "https://x"), response=httpx.Response(400, request=httpx.Request("GET", "https://x"))), False),
    ("http_401", httpx.HTTPStatusError("401", request=httpx.Request("GET", "https://x"), response=httpx.Response(401, request=httpx.Request("GET", "https://x"))), False),
    ("http_403", httpx.HTTPStatusError("403", request=httpx.Request("GET", "https://x"), response=httpx.Response(403, request=httpx.Request("GET", "https://x"))), False),
    ("http_404", httpx.HTTPStatusError("404", request=httpx.Request("GET", "https://x"), response=httpx.Response(404, request=httpx.Request("GET", "https://x"))), False),
    ("value_error", ValueError("bad"), False),
    ("type_error", TypeError("bad type"), False),
    ("key_error", KeyError("missing"), False),
    ("runtime_non_429", RuntimeError("generic failure"), False),
    ("timeout_os_error", TimeoutError("timed out"), False),
]

CHUNK_TEXT_CASES = [
    ("plain_str", "hello world", "hello world"),
    ("empty_str", "", ""),
    ("single_text_block", [{"type": "text", "text": "alpha"}], "alpha"),
    ("multi_text_blocks", [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "ab"),
    ("ignores_non_text_block", [{"type": "image", "url": "x"}, {"type": "text", "text": "ok"}], "ok"),
    ("ignores_signature_empty", [{"type": "text", "text": "", "extras": {"signature": "s"}}], ""),
    ("empty_list", [], ""),
    ("none_value", None, ""),
    ("integer_value", 42, ""),
    ("dict_value", {"text": "wrong shape"}, ""),
    ("list_with_non_dict", ["str", {"type": "text", "text": "yes"}], "yes"),
    ("missing_text_key", [{"type": "text"}], ""),
]

TIMESTAMP_URL_CASES = [
    ("zero", "vid1", 0, "https://www.youtube.com/watch?v=vid1&t=0s"),
    ("sub_second", "vid1", 0.9, "https://www.youtube.com/watch?v=vid1&t=0s"),
    ("float_seconds", "vid1", 29.8, "https://www.youtube.com/watch?v=vid1&t=29s"),
    ("exact_minute", "vid2", 60.0, "https://www.youtube.com/watch?v=vid2&t=60s"),
    ("over_hour", "vid3", 3661.4, "https://www.youtube.com/watch?v=vid3&t=3661s"),
]


class TestWorkflowGraphFeature(unittest.TestCase):
    """55+ standalone unit and integration tests for the LangGraph RAG workflow."""

    def test_rewrite_question_uses_history_and_strips_output(self):
        rewriter = MagicMock()
        rewriter.invoke.return_value = "  Standalone AI query? \n"
        history = [HumanMessage(content="Q1"), AIMessage(content="A1")]

        with patch.object(workflow, "create_question_rewriter", return_value=rewriter):
            res = workflow.rewrite_question({"question": "Explain it", "chat_history": history})

        self.assertEqual(res, {"standalone_question": "Standalone AI query?"})
        rewriter.invoke.assert_called_once_with({"chat_history": history, "question": "Explain it"})

    def test_rewrite_question_falls_back_to_original_when_blank(self):
        rewriter = MagicMock()
        rewriter.invoke.return_value = "   \n\t  "

        with patch.object(workflow, "create_question_rewriter", return_value=rewriter):
            res = workflow.rewrite_question({"question": "What is AI?"})

        self.assertEqual(res, {"standalone_question": "What is AI?"})

    def test_retrieve_documents_filters_by_threshold_and_video_id(self):
        docs = [
            (Document(page_content="Exact threshold", metadata={"video_id": "v1"}), 0.52),
            (Document(page_content="Above threshold", metadata={"video_id": "v1"}), 0.88),
            (Document(page_content="Just below", metadata={"video_id": "v1"}), 0.5199),
            (Document(page_content="Way below", metadata={"video_id": "v1"}), 0.1),
        ]
        store = MagicMock()
        store.similarity_search_with_relevance_scores.return_value = docs

        with patch.object(workflow, "get_vector_store", return_value=store):
            res = workflow.retrieve_documents({"standalone_question": "AI", "video_id": "v1"})

        self.assertEqual([d.page_content for d in res["retrieved_docs"]], ["Exact threshold", "Above threshold"])
        store.similarity_search_with_relevance_scores.assert_called_once_with(
            "AI", k=5, filter={"video_id": "v1"}
        )

    def test_retrieve_documents_uses_none_filter_when_video_id_missing_or_empty(self):
        store = MagicMock()
        store.similarity_search_with_relevance_scores.return_value = []

        with patch.object(workflow, "get_vector_store", return_value=store):
            workflow.retrieve_documents({"standalone_question": "AI", "video_id": ""})
            workflow.retrieve_documents({"standalone_question": "AI", "video_id": None})

        self.assertEqual(
            store.similarity_search_with_relevance_scores.call_args_list[0].kwargs["filter"],
            None,
        )
        self.assertEqual(
            store.similarity_search_with_relevance_scores.call_args_list[1].kwargs["filter"],
            None,
        )

    def test_check_relevance_true_and_false(self):
        doc = Document(page_content="hi", metadata={})
        self.assertEqual(workflow.check_relevance({"retrieved_docs": [doc]}), {"has_relevant_context": True})
        self.assertEqual(workflow.check_relevance({"retrieved_docs": []}), {"has_relevant_context": False})
        self.assertEqual(workflow.check_relevance({}), {"has_relevant_context": False})

    def test_route_after_retrieval(self):
        self.assertEqual(workflow.route_after_retrieval({"has_relevant_context": True}), "generate_answer")
        self.assertEqual(workflow.route_after_retrieval({"has_relevant_context": False}), "fallback")

    def test_generate_answer_joins_context_and_passes_history(self):
        chain = MagicMock()
        chain.invoke.return_value = "Final answer"
        docs = [Document(page_content="Chunk 1"), Document(page_content="Chunk 2")]
        history = [HumanMessage(content="Hi")]

        with patch.object(workflow, "create_rag_chain", return_value=chain):
            res = workflow.generate_answer({
                "retrieved_docs": docs,
                "question": "What?",
                "chat_history": history,
            })

        self.assertEqual(res, {"answer": "Final answer"})
        chain.invoke.assert_called_once_with({
            "context": "Chunk 1\n\nChunk 2",
            "question": "What?",
            "chat_history": history,
        })

    def test_generate_answer_defaults_missing_optional_state(self):
        chain = MagicMock()
        chain.invoke.return_value = "Answer"
        with patch.object(workflow, "create_rag_chain", return_value=chain):
            res = workflow.generate_answer({"question": "What?"})
        self.assertEqual(res, {"answer": "Answer"})
        chain.invoke.assert_called_once_with({"context": "", "question": "What?", "chat_history": []})

    def test_generate_answer_logs_and_reraises_on_failure(self):
        chain = MagicMock()
        chain.invoke.side_effect = ConnectionError("down")
        with (
            patch.object(workflow, "create_rag_chain", return_value=chain),
            self.assertLogs(workflow.logger, level="ERROR") as logs,
        ):
            with self.assertRaises(ConnectionError):
                workflow.generate_answer({"question": "What?"})
        self.assertTrue(any("Answer generation failed" in line for line in logs.output))

    def test_fallback_clears_sources(self):
        res = workflow.fallback({"question": "cake"})
        self.assertIn("couldn't find sufficiently relevant", res["answer"])
        self.assertEqual(res["sources"], [])

    def test_update_chat_history_appends_and_caps_at_ten(self):
        existing = [HumanMessage(content=f"m{i}") for i in range(10)]
        res = workflow.update_chat_history({"question": "q", "answer": "a", "chat_history": existing})
        hist = res["chat_history"]
        self.assertEqual(len(hist), 10)
        self.assertEqual(hist[0].content, "m2")
        self.assertEqual(hist[-2].content, "q")
        self.assertEqual(hist[-1].content, "a")

    def test_update_chat_history_from_empty_state(self):
        res = workflow.update_chat_history({"question": "q1", "answer": "a1"})
        self.assertEqual(len(res["chat_history"]), 2)

    def test_create_sources_skips_missing_video_id_and_handles_none_timings(self):
        docs = [
            Document(page_content="A", metadata={"video_id": "v1", "start": 12.9, "duration": 5.0}),
            Document(page_content="B", metadata={"video_id": "v2", "start": None, "duration": None}),
            Document(page_content="C", metadata={"start": 30.0}),
            Document(page_content="D", metadata={}),
        ]
        res = workflow.create_sources({"retrieved_docs": docs})
        self.assertEqual(len(res["sources"]), 2)
        self.assertEqual(res["sources"][0]["url"], "https://www.youtube.com/watch?v=v1&t=12s")
        self.assertEqual(res["sources"][1]["start_time"], 0)
        self.assertEqual(res["sources"][1]["duration"], 0)

    def test_compiled_graph_handles_exhausted_retries_by_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(workflow, "CHECKPOINT_DB", str(Path(tmp) / "cp.sqlite")):
                graph = workflow.build_rag_workflow()
            try:
                rewriter = MagicMock()
                rewriter.invoke.side_effect = ConnectionError("always failing")
                with patch.object(workflow, "create_question_rewriter", return_value=rewriter):
                    with self.assertRaises(ConnectionError):
                        graph.invoke(
                            {"question": "Q", "video_id": None},
                            config={"configurable": {"thread_id": "exhaust-1"}},
                        )
                self.assertEqual(rewriter.invoke.call_count, 3)
            finally:
                conn = getattr(graph.checkpointer, "conn", None)
                if isinstance(conn, sqlite3.Connection):
                    conn.close()

    def test_compiled_graph_preserves_last_ten_messages_across_six_turns(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(workflow, "CHECKPOINT_DB", str(Path(tmp) / "cp6.sqlite")):
                graph = workflow.build_rag_workflow()
            try:
                doc = Document(page_content="ctx", metadata={"video_id": "v1", "start": 1.0, "duration": 1.0})
                store = MagicMock()
                store.similarity_search_with_relevance_scores.return_value = [(doc, 0.9)]
                rewriter = MagicMock()
                rewriter.invoke.side_effect = lambda inp: inp["question"]
                chain = MagicMock()
                chain.invoke.side_effect = lambda inp: f"Ans:{inp['question']}"
                cfg = {"configurable": {"thread_id": "six-turns"}}

                with (
                    patch.object(workflow, "get_vector_store", return_value=store),
                    patch.object(workflow, "create_question_rewriter", return_value=rewriter),
                    patch.object(workflow, "create_rag_chain", return_value=chain),
                ):
                    for turn in range(6):
                        out = graph.invoke({"question": f"Q{turn}", "video_id": "v1"}, config=cfg)

                self.assertEqual(len(out["chat_history"]), 10)
                self.assertEqual(out["chat_history"][0].content, "Q1")
                self.assertEqual(out["chat_history"][-1].content, "Ans:Q5")
            finally:
                conn = getattr(graph.checkpointer, "conn", None)
                if isinstance(conn, sqlite3.Connection):
                    conn.close()


for _name, _exc, _expected in RETRY_CASES:
    def _make_retry_test(exc=_exc, expected=_expected):
        def _test(self):
            self.assertEqual(workflow.should_retry(exc), expected)
        return _test
    setattr(TestWorkflowGraphFeature, f"test_should_retry_{_name}", _make_retry_test())

for _name, _content, _expected in CHUNK_TEXT_CASES:
    def _make_chunk_test(content=_content, expected=_expected):
        def _test(self):
            self.assertEqual(workflow.extract_chunk_text(content), expected)
        return _test
    setattr(TestWorkflowGraphFeature, f"test_extract_chunk_text_{_name}", _make_chunk_test())

for _name, _vid, _start, _expected in TIMESTAMP_URL_CASES:
    def _make_ts_test(vid=_vid, start=_start, expected=_expected):
        def _test(self):
            self.assertEqual(workflow.create_youtube_timestamp_url(vid, start), expected)
        return _test
    setattr(TestWorkflowGraphFeature, f"test_timestamp_url_{_name}", _make_ts_test())

# Relevance threshold boundary sweep around 0.52
for _idx, (_score, _should_keep) in enumerate([
    (0.0, False),
    (0.25, False),
    (0.51, False),
    (0.519, False),
    (0.52, True),
    (0.521, True),
    (0.75, True),
    (1.0, True),
]):
    def _make_threshold_test(score=_score, should_keep=_should_keep):
        def _test(self):
            store = MagicMock()
            store.similarity_search_with_relevance_scores.return_value = [
                (Document(page_content="txt", metadata={"video_id": "v1"}), score)
            ]
            with patch.object(workflow, "get_vector_store", return_value=store):
                out = workflow.retrieve_documents({"standalone_question": "q", "video_id": "v1"})
            self.assertEqual(len(out["retrieved_docs"]), 1 if should_keep else 0)
        return _test
    setattr(TestWorkflowGraphFeature, f"test_relevance_boundary_{_idx}", _make_threshold_test())
