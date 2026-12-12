import io
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import httpx
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from youtube_transcript_api import NoTranscriptFound

# Ensure module-level startup checks work even in environments without a .env key.
os.environ.setdefault("GEMINI_API_KEY", "test-api-key")

import api
import main
import rag
import transcript
import workflow


class TestTranscript(unittest.TestCase):
    """Unit tests for YouTube URL parsing and transcript extraction."""

    def test_extract_video_id_supported_formats(self):
        cases = [
            ("https://www.youtube.com/watch?v=uMzUB89uSxU", "uMzUB89uSxU"),
            ("https://youtu.be/uMzUB89uSxU", "uMzUB89uSxU"),
            ("https://www.youtube.com/shorts/uMzUB89uSxU", "uMzUB89uSxU"),
            ("https://www.youtube.com/embed/uMzUB89uSxU", "uMzUB89uSxU"),
            ("https://www.youtube.com/live/uMzUB89uSxU", "uMzUB89uSxU"),
            ("  https://youtu.be/uMzUB89uSxU?t=10  ", "uMzUB89uSxU"),
        ]
        for url, expected in cases:
            with self.subTest(url=url):
                self.assertEqual(transcript.extract_video_id(url), expected)

    def test_extract_video_id_rejects_invalid_urls(self):
        invalid_urls = [
            "",
            "not-a-url",
            "https://example.com/watch?v=uMzUB89uSxU",
            "https://youtu.be/",
            "https://www.youtube.com/watch?list=abc",
            "https://www.youtube.com/shorts/",
        ]
        for url in invalid_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    transcript.extract_video_id(url)

    def test_get_transcript_returns_normalized_chunks(self):
        fake_snippets = [
            SimpleNamespace(text="Hello world", start=0.0, duration=2.5),
            SimpleNamespace(text="Next line", start=2.5, duration=3.0),
        ]
        fake_transcript = MagicMock()
        fake_transcript.fetch.return_value = fake_snippets
        fake_list = MagicMock()
        fake_list.find_transcript.return_value = fake_transcript

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = fake_list
            chunks = transcript.get_transcript("uMzUB89uSxU")

        self.assertEqual(
            chunks,
            [
                {"text": "Hello world", "start": 0.0, "duration": 2.5},
                {"text": "Next line", "start": 2.5, "duration": 3.0},
            ],
        )

    def test_get_transcript_falls_back_to_translated_and_available_tracks(self):
        translated_track = MagicMock()
        translated_track.fetch.return_value = [SimpleNamespace(text="Translated text", start=1.0, duration=2.0)]

        spanish_track = MagicMock()
        spanish_track.is_translatable = True
        spanish_track.translate.return_value = translated_track

        fake_list = MagicMock()
        fake_list.find_transcript.side_effect = NoTranscriptFound("vid", ["en"], {})
        fake_list.__iter__.return_value = iter([spanish_track])

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = fake_list
            chunks = transcript.get_transcript("vid")

        self.assertEqual(chunks[0]["text"], "Translated text")
        spanish_track.translate.assert_called_once_with("en")

    def test_get_transcript_falls_back_to_first_available_when_untranslatable(self):
        untranslatable_track = MagicMock()
        untranslatable_track.is_translatable = False
        untranslatable_track.fetch.return_value = [SimpleNamespace(text="Original text", start=0.5, duration=1.5)]

        fake_list = MagicMock()
        fake_list.find_transcript.side_effect = NoTranscriptFound("vid", ["en"], {})
        fake_list.__iter__.return_value = iter([untranslatable_track])

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = fake_list
            chunks = transcript.get_transcript("vid")

        self.assertEqual(chunks[0]["text"], "Original text")

    def test_get_transcript_rejects_empty_text(self):
        fake_transcript = MagicMock()
        fake_transcript.fetch.return_value = [SimpleNamespace(text="   ", start=0.0, duration=1.0)]
        fake_list = MagicMock()
        fake_list.find_transcript.return_value = fake_transcript

        with patch.object(transcript, "YouTubeTranscriptApi") as mock_api:
            mock_api.return_value.list.return_value = fake_list
            with self.assertRaises(ValueError):
                transcript.get_transcript("uMzUB89uSxU")


class TestRagHelpers(unittest.TestCase):
    """Unit tests for snippet merging, Chroma indexing, retries, and metadata queries."""

    def test_merge_transcript_snippets_groups_short_snippets_with_timestamps(self):
        snippets = [
            {"text": "First short part.", "start": 10.0, "duration": 2.0},
            {"text": "Second short part.", "start": 12.0, "duration": 2.5},
            {"text": "Third short part.", "start": 14.5, "duration": 3.0},
            {"text": "Fourth short part.", "start": 17.5, "duration": 2.0},
        ]
        docs = rag.merge_transcript_snippets(snippets, "vid1", target_chars=40, overlap_snippets=1)

        self.assertGreaterEqual(len(docs), 2)
        self.assertEqual(docs[0].page_content, "First short part. Second short part.")
        self.assertEqual(docs[0].metadata["start"], 10.0)
        self.assertEqual(docs[0].metadata["duration"], 4.5)
        self.assertIn("Second short part.", docs[1].page_content)

    def test_add_documents_with_retry_handles_rate_limit(self):
        vector_store = MagicMock()
        vector_store.add_documents.side_effect = [
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            RuntimeError("429 rate limit"),
            None,
        ]

        with patch("rag.time.sleep") as mock_sleep:
            rag.add_documents_with_retry(vector_store, ["doc"], ["id1"], max_retries=5)

        self.assertEqual(vector_store.add_documents.call_count, 3)
        self.assertEqual([call.args[0] for call in mock_sleep.call_args_list], [2, 4])

    def test_add_documents_with_retry_raises_immediately_on_non_rate_limit(self):
        vector_store = MagicMock()
        vector_store.add_documents.side_effect = ValueError("Invalid payload")

        with patch("rag.time.sleep") as mock_sleep:
            with self.assertRaises(ValueError):
                rag.add_documents_with_retry(vector_store, ["doc"], ["id1"], max_retries=5)

        mock_sleep.assert_not_called()

    def test_create_vector_store_skips_existing_ids_and_batches_missing(self):
        fake_store = MagicMock()
        fake_store.get.return_value = {"ids": ["vid1_0"]}
        long_text = "word " * 190
        transcript_data = [
            {"text": f"{i} {long_text}", "start": float(i), "duration": 1.0}
            for i in range(25)
        ]

        with (
            patch.object(rag, "get_vector_store", return_value=fake_store),
            patch.object(rag, "add_documents_with_retry") as mock_add,
        ):
            result = rag.create_vector_store(transcript_data, "vid1")

        self.assertIs(result, fake_store)
        self.assertEqual(mock_add.call_count, 2)
        first_batch_ids = mock_add.call_args_list[0].args[2]
        second_batch_ids = mock_add.call_args_list[1].args[2]
        self.assertEqual(len(first_batch_ids), 20)
        self.assertEqual(len(second_batch_ids), 4)
        self.assertNotIn("vid1_0", first_batch_ids)

    def test_create_vector_store_replace_existing_deletes_prior_chunks(self):
        fake_store = MagicMock()
        fake_store.get.return_value = {"ids": []}
        transcript_data = [{"text": "Hello world", "start": 0.0, "duration": 1.0}]

        with (
            patch.object(rag, "get_vector_store", return_value=fake_store),
            patch.object(rag, "add_documents_with_retry"),
        ):
            rag.create_vector_store(transcript_data, "vid1", replace_existing=True)

        fake_store.delete.assert_called_once_with(where={"video_id": "vid1"})

    def test_create_vector_store_rejects_empty_transcript(self):
        with self.assertRaises(ValueError):
            rag.create_vector_store([], "vid1")

    def test_get_video_ids_returns_sorted_unique_ids(self):
        fake_store = MagicMock()
        fake_store.get.return_value = {
            "metadatas": [
                {"video_id": "vid_b"},
                None,
                {},
                {"video_id": "vid_a"},
                {"video_id": "vid_b"},
            ]
        }
        self.assertEqual(rag.get_video_ids(fake_store), ["vid_a", "vid_b"])

    def test_get_vector_store_uses_remote_host_when_configured(self):
        with (
            patch.object(rag, "CHROMA_HOST", "chroma.internal"),
            patch.object(rag, "CHROMA_PORT", 9000),
            patch.object(rag, "CHROMA_SSL", True),
            patch.object(rag, "Chroma") as mock_chroma,
        ):
            rag.get_vector_store()

        mock_chroma.assert_called_once_with(
            collection_name=rag.CHROMA_COLLECTION,
            embedding_function=rag.embeddings,
            host="chroma.internal",
            port=9000,
            ssl=True,
        )


class TestWorkflowNodes(unittest.TestCase):
    """Unit tests for individual LangGraph nodes, routing, and retry predicates."""

    def test_should_retry_handles_429_and_default_exceptions(self):
        req = httpx.Request("POST", "https://example.com")
        resp_429 = httpx.Response(429, request=req)
        resp_400 = httpx.Response(400, request=req)

        self.assertTrue(workflow.should_retry(RuntimeError("429 RESOURCE_EXHAUSTED")))
        self.assertTrue(workflow.should_retry(httpx.HTTPStatusError("rate limit", request=req, response=resp_429)))
        self.assertTrue(workflow.should_retry(ConnectionError("network drop")))
        self.assertFalse(workflow.should_retry(httpx.HTTPStatusError("bad request", request=req, response=resp_400)))
        self.assertFalse(workflow.should_retry(ValueError("invalid value")))

    def test_check_relevance_and_routing(self):
        doc = Document(page_content="AI info", metadata={"video_id": "v1"})
        self.assertEqual(workflow.check_relevance({"retrieved_docs": [doc]}), {"has_relevant_context": True})
        self.assertEqual(workflow.check_relevance({"retrieved_docs": []}), {"has_relevant_context": False})
        self.assertEqual(workflow.route_after_retrieval({"has_relevant_context": True}), "generate_answer")
        self.assertEqual(workflow.route_after_retrieval({"has_relevant_context": False}), "fallback")

    def test_update_chat_history_keeps_latest_ten_messages(self):
        existing = [HumanMessage(content=f"msg-{i}") for i in range(10)]
        updated = workflow.update_chat_history({
            "question": "latest q",
            "answer": "latest a",
            "chat_history": existing,
        })
        history = updated["chat_history"]
        self.assertEqual(len(history), 10)
        self.assertEqual(history[-2].content, "latest q")
        self.assertEqual(history[-1].content, "latest a")
        self.assertEqual(history[0].content, "msg-2")

    def test_create_sources_handles_missing_and_none_metadata(self):
        docs = [
            Document(page_content="Valid", metadata={"video_id": "abc", "start": 65.8, "duration": 4.2}),
            Document(page_content="No timing", metadata={"video_id": "xyz", "start": None, "duration": None}),
            Document(page_content="Missing ID", metadata={"start": 10}),
        ]
        result = workflow.create_sources({"retrieved_docs": docs})
        self.assertEqual(len(result["sources"]), 2)
        self.assertEqual(result["sources"][0]["url"], "https://www.youtube.com/watch?v=abc&t=65s")
        self.assertEqual(result["sources"][1]["start_time"], 0)
        self.assertEqual(result["sources"][1]["duration"], 0)

    def test_extract_chunk_text_supports_strings_and_content_blocks(self):
        self.assertEqual(workflow.extract_chunk_text("hello"), "hello")
        self.assertEqual(
            workflow.extract_chunk_text([{"type": "text", "text": "part 1 "}, {"type": "text", "text": "part 2"}]),
            "part 1 part 2",
        )
        self.assertEqual(workflow.extract_chunk_text([]), "")


class TestMainCLI(unittest.TestCase):
    """Unit tests for CLI helpers, summarization mode, thread files, and display logic."""

    def test_summarize_transcript_runs_map_reduce(self):
        transcript_data = [{"text": "Alpha beta gamma.", "start": 0.0, "duration": 2.0}]
        fake_map = MagicMock()
        fake_map.invoke.return_value = "Chunk summary"
        fake_reduce = MagicMock()
        fake_reduce.invoke.return_value = "Final summary"

        with (
            patch.object(main, "map_chain", fake_map),
            patch.object(main, "reduce_chain", fake_reduce),
        ):
            result = main.summarize_transcript(transcript_data, "English")

        self.assertEqual(result, "Final summary")
        fake_map.invoke.assert_called_once()
        fake_reduce.invoke.assert_called_once_with({
            "summaries": "Chunk summary",
            "language": "English",
        })

    def test_summarize_transcript_rejects_empty_transcript(self):
        with self.assertRaises(ValueError):
            main.summarize_transcript([], "English")

    def test_load_transcript_for_video_falls_back_to_chromadb(self):
        fake_store = MagicMock()
        fake_store.get.return_value = {
            "ids": ["v1_1", "v1_0"],
            "documents": ["Second chunk", "First chunk"],
            "metadatas": [
                {"video_id": "v1", "start": 15.0, "duration": 5.0},
                {"video_id": "v1", "start": 0.0, "duration": 5.0},
            ],
        }
        with patch.object(main, "get_transcript", side_effect=RuntimeError("offline")):
            chunks = main.load_transcript_for_video(fake_store, "v1")

        self.assertEqual([c["text"] for c in chunks], ["First chunk", "Second chunk"])

    def test_main_summarization_mode_flow(self):
        fake_store = MagicMock()
        stdout_buffer = io.StringIO()
        with (
            patch.object(main, "connect_vector_store", return_value=fake_store),
            patch.object(main, "get_video_ids", return_value=["v1"]),
            patch.object(main, "load_transcript_for_video", return_value=[{"text": "Topic", "start": 0.0, "duration": 1.0}]),
            patch.object(main, "summarize_transcript", return_value="Concise video summary"),
            patch("builtins.input", side_effect=["done", "1", "1", "", "n"]),
            patch("sys.stdout", stdout_buffer),
        ):
            main.main()

        output = stdout_buffer.getvalue()
        self.assertIn("========== SUMMARY ==========", output)
        self.assertIn("Concise video summary", output)

    def test_thread_persistence_and_reset_helpers(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            thread_file = Path(tmp_dir) / "current_thread.txt"
            with patch.object(main, "THREAD_FILE", thread_file):
                first_id = main.load_or_create_thread_id()
                self.assertTrue(first_id)
                self.assertEqual(main.load_or_create_thread_id(), first_id)

                thread_file.write_text("   ")
                regenerated_id = main.load_or_create_thread_id()
                self.assertNotEqual(regenerated_id.strip(), "")

                new_cfg = main.create_new_thread_config()
                new_id = new_cfg["configurable"]["thread_id"]
                self.assertNotEqual(new_id, regenerated_id)
                self.assertEqual(thread_file.read_text().strip(), new_id)

    def test_select_video_scope_options(self):
        with patch("builtins.input", side_effect=["2"]):
            self.assertEqual(main.select_video_scope(["v1", "v2"]), (True, None))

        with patch("builtins.input", side_effect=["1", "2"]):
            self.assertEqual(main.select_video_scope(["v1", "v2"]), (True, "v2"))

        with patch("builtins.input", side_effect=["1", "99"]):
            self.assertEqual(main.select_video_scope(["v1", "v2"]), (False, None))

        with patch("builtins.input", side_effect=["bad"]):
            self.assertEqual(main.select_video_scope(["v1", "v2"]), (False, None))


class TestWorkflowIntegration(unittest.TestCase):
    """Integration tests exercising the compiled LangGraph pipeline and CLI loop."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_checkpoints.sqlite"
        self.thread_file = Path(self.tmp_dir.name) / "current_thread.txt"

        with patch.object(workflow, "CHECKPOINT_DB", str(self.db_path)):
            self.graph = workflow.build_rag_workflow()

    def tearDown(self):
        conn = getattr(self.graph.checkpointer, "conn", None)
        if isinstance(conn, sqlite3.Connection):
            conn.close()
        self.tmp_dir.cleanup()

    def test_full_graph_followup_and_fallback_clears_stale_sources(self):
        relevant_doc = Document(
            page_content="AI stands for artificial intelligence.",
            metadata={"video_id": "v1", "start": 29.0, "duration": 4.0},
        )
        fake_store = MagicMock()
        fake_store.similarity_search_with_relevance_scores.side_effect = [
            [(relevant_doc, 0.85)],
            [(relevant_doc, 0.78)],
            [(relevant_doc, 0.20)],
        ]

        fake_rewriter = MagicMock()
        fake_rewriter.invoke.side_effect = [
            "What is AI?",
            "Tell me more about artificial intelligence.",
            "What is the cake recipe?",
        ]

        fake_rag_chain = MagicMock()
        fake_rag_chain.invoke.side_effect = [
            "AI means artificial intelligence.",
            "It simulates human intelligence.",
        ]

        config = {"configurable": {"thread_id": "integration-thread-1"}}

        with (
            patch.object(workflow, "get_vector_store", return_value=fake_store),
            patch.object(workflow, "create_question_rewriter", return_value=fake_rewriter),
            patch.object(workflow, "create_rag_chain", return_value=fake_rag_chain),
        ):
            turn1 = self.graph.invoke({"question": "What is AI?", "video_id": "v1"}, config=config)
            self.assertEqual(turn1["answer"], "AI means artificial intelligence.")
            self.assertEqual(len(turn1["sources"]), 1)

            turn2 = self.graph.invoke({"question": "Tell me more", "video_id": "v1"}, config=config)
            self.assertEqual(len(turn2["chat_history"]), 4)
            rewriter_turn2_history = fake_rewriter.invoke.call_args_list[1].args[0]["chat_history"]
            self.assertEqual(len(rewriter_turn2_history), 2)

            turn3 = self.graph.invoke({"question": "Cake recipe?", "video_id": "v1"}, config=config)
            self.assertIn("couldn't find sufficiently relevant", turn3["answer"])
            self.assertEqual(turn3["sources"], [])

    def test_graph_retry_policy_recovers_from_429_rate_limit(self):
        doc = Document(page_content="AI info", metadata={"video_id": "v1", "start": 10.0, "duration": 2.0})
        fake_store = MagicMock()
        fake_store.similarity_search_with_relevance_scores.return_value = [(doc, 0.9)]

        fake_rewriter = MagicMock()
        fake_rewriter.invoke.side_effect = [
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            RuntimeError("429 RESOURCE_EXHAUSTED"),
            "What is AI?",
        ]

        fake_rag_chain = MagicMock()
        fake_rag_chain.invoke.return_value = "AI answer after 429 retry."

        with (
            patch.object(workflow, "get_vector_store", return_value=fake_store),
            patch.object(workflow, "create_question_rewriter", return_value=fake_rewriter),
            patch.object(workflow, "create_rag_chain", return_value=fake_rag_chain),
        ):
            result = self.graph.invoke(
                {"question": "What is AI?", "video_id": "v1"},
                config={"configurable": {"thread_id": "retry-429-integration"}},
            )

        self.assertEqual(fake_rewriter.invoke.call_count, 3)
        self.assertEqual(result["answer"], "AI answer after 429 retry.")

    def test_cli_logs_failed_workflow_and_continues_session(self):
        fake_graph = MagicMock()
        fake_graph.stream.side_effect = [
            ConnectionError("API unavailable"),
            [
                ("messages", (SimpleNamespace(content="Recovered answer"), {"langgraph_node": "generate_answer"})),
                ("updates", {"create_sources": {"sources": []}}),
            ],
        ]

        stdout_buffer = io.StringIO()
        with (
            patch.object(main, "THREAD_FILE", self.thread_file),
            patch.object(main, "rag_workflow", fake_graph),
            patch("builtins.input", side_effect=["first question", "new", "second question", "exit"]),
            patch("sys.stdout", stdout_buffer),
            self.assertLogs(level="ERROR") as captured_logs,
        ):
            main.run_qa_loop("v1")

        output = stdout_buffer.getvalue()
        self.assertTrue(any("LangGraph workflow failed" in msg for msg in captured_logs.output))
        self.assertIn("Something went wrong while processing your question.", output)
        self.assertIn("New conversation started!", output)
        self.assertIn("Recovered answer", output)
        self.assertIn("Exiting application...", output)


class TestFastAPI(unittest.TestCase):
    """Integration tests for the multi-user FastAPI layer."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp_dir.name) / "api_checkpoints.sqlite")
        self.state_db_path = str(Path(self.tmp_dir.name) / "api_state.sqlite")
        self.test_store = api.SqliteAppStore(self.state_db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_api_auth_session_isolation_jobs_rate_limit_and_streaming(self):
        doc = Document(
            page_content="AI stands for artificial intelligence.",
            metadata={"video_id": "v1", "start": 29.0, "duration": 4.0},
        )
        fake_store = MagicMock()
        fake_store.get.return_value = {"metadatas": [{"video_id": "v1"}]}
        fake_store.similarity_search_with_relevance_scores.return_value = [(doc, 0.85)]

        fake_rewriter = MagicMock()
        fake_rewriter.invoke.side_effect = lambda inp: inp["question"]

        seen_histories = []

        class FakeRagChain:
            def invoke(self, inp):
                seen_histories.append(list(inp["chat_history"]))
                return f"Answer for: {inp['question']}"

        with (
            patch.object(api, "CHECKPOINT_DB", self.db_path),
            patch.object(api, "app_store", self.test_store),
            patch.object(api, "API_ACCESS_KEY", "secret-access-key"),
            patch.object(api, "RATE_LIMIT_PER_MINUTE", 25),
            patch.object(api, "get_vector_store", return_value=fake_store),
            patch.object(workflow, "get_vector_store", return_value=fake_store),
            patch.object(workflow, "create_question_rewriter", return_value=fake_rewriter),
            patch.object(workflow, "create_rag_chain", return_value=FakeRagChain()),
            patch.object(api, "load_transcript_for_video", return_value=[{"text": "AI text", "start": 0.0, "duration": 2.0}]),
            patch.object(api, "summarize_transcript", return_value="API summary text"),
        ):
            with TestClient(api.app) as client:
                # Public health check stays open; protected routes require authentication.
                self.assertEqual(client.get("/health").json(), {"status": "ok"})
                self.assertEqual(client.get("/videos").status_code, 401)
                self.assertEqual(client.post("/auth/token", json={"api_key": "wrong"}).status_code, 401)

                alice_token = client.post(
                    "/auth/token",
                    json={"api_key": "secret-access-key", "user_id": "alice"},
                ).json()["access_token"]
                bob_token = client.post(
                    "/auth/token",
                    json={"api_key": "secret-access-key", "user_id": "bob"},
                ).json()["access_token"]

                alice_headers = {"Authorization": f"Bearer {alice_token}"}
                bob_headers = {"Authorization": f"Bearer {bob_token}"}

                # Tampered tokens must be rejected.
                self.assertEqual(
                    client.get("/videos", headers={"Authorization": f"Bearer {alice_token}x"}).status_code,
                    401,
                )

                self.assertEqual(client.get("/videos", headers=alice_headers).json(), {"videos": ["v1"]})

                new_resp = client.post("/chat/new", headers=alice_headers)
                self.assertEqual(new_resp.status_code, 200)
                shared_thread_id = new_resp.json()["thread_id"]

                # User Alice sends turn 1; Bob uses the same thread_id and must stay isolated.
                alice_resp = client.post(
                    "/chat",
                    headers=alice_headers,
                    json={"question": "First Q", "video_id": "v1", "thread_id": shared_thread_id, "stream": False},
                )
                self.assertEqual(alice_resp.status_code, 200)
                self.assertEqual(alice_resp.json()["answer"], "Answer for: First Q")
                self.assertEqual(len(alice_resp.json()["sources"]), 1)

                bob_resp = client.post(
                    "/chat",
                    headers=bob_headers,
                    json={"question": "Bob Q", "video_id": "v1", "thread_id": shared_thread_id, "stream": False},
                )
                self.assertEqual(bob_resp.status_code, 200)
                self.assertEqual(seen_histories[1], [])

                alice_resp_2 = client.post(
                    "/chat",
                    headers=alice_headers,
                    json={"question": "Follow up", "video_id": "v1", "thread_id": shared_thread_id, "stream": False},
                )
                self.assertEqual(alice_resp_2.status_code, 200)
                self.assertEqual(len(seen_histories[2]), 2)

                # Chat history endpoint must return Alice's turns and isolate Bob's.
                alice_hist = client.get(f"/chat/{shared_thread_id}", headers=alice_headers)
                self.assertEqual(alice_hist.status_code, 200)
                self.assertEqual(len(alice_hist.json()["messages"]), 4)
                bob_hist = client.get(f"/chat/{shared_thread_id}", headers=bob_headers)
                self.assertEqual(bob_hist.status_code, 200)
                self.assertEqual(len(bob_hist.json()["messages"]), 2)

                # SSE streaming endpoint check.
                stream_resp = client.post(
                    "/chat",
                    headers=alice_headers,
                    json={"question": "Stream Q", "video_id": "v1", "thread_id": shared_thread_id, "stream": True},
                )
                self.assertEqual(stream_resp.status_code, 200)
                self.assertIn("event: sources", stream_resp.text)
                self.assertIn("event: done", stream_resp.text)

                # Background job summarization & ownership isolation check.
                bg_resp = client.post(
                    "/videos/summarize",
                    headers=alice_headers,
                    json={"video_id": "v1", "language": "English", "background": True},
                )
                self.assertEqual(bg_resp.status_code, 202)
                job_id = bg_resp.json()["job_id"]

                # Bob cannot access Alice's job.
                self.assertEqual(client.get(f"/jobs/{job_id}", headers=bob_headers).status_code, 404)

                import time as _time
                job_data = None
                for _ in range(40):
                    poll = client.get(f"/jobs/{job_id}", headers=alice_headers)
                    if poll.json()["status"] == "completed":
                        job_data = poll.json()
                        break
                    _time.sleep(0.05)
                self.assertIsNotNone(job_data)
                self.assertEqual(job_data["result"]["summary"], "API summary text")

                bad_index = client.post("/videos/index", headers=alice_headers, json={"url": "https://youtu.be/"})
                self.assertEqual(bad_index.status_code, 400)

                with patch.object(api, "get_transcript", side_effect=NoTranscriptFound("v1", ["en"], {})):
                    no_tr = client.post(
                        "/videos/index",
                        headers=alice_headers,
                        json={"url": "https://youtu.be/uMzUB89uSxU"},
                    )
                    self.assertEqual(no_tr.status_code, 400)

                # Rate limiting check using a fresh user so earlier calls don't pre-fill the window.
                charlie_token = client.post(
                    "/auth/token",
                    json={"api_key": "secret-access-key", "user_id": "charlie"},
                ).json()["access_token"]
                charlie_headers = {"Authorization": f"Bearer {charlie_token}"}
                with patch.object(api, "RATE_LIMIT_PER_MINUTE", 1):
                    self.assertEqual(client.get("/videos", headers=charlie_headers).status_code, 200)
                    self.assertEqual(client.get("/videos", headers=charlie_headers).status_code, 429)


if __name__ == "__main__":
    unittest.main()
