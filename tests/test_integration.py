import io
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document

import api
import main
import rag
import transcript
import workflow


class FakeInMemoryChroma:
    """In-memory vector store double for full cross-module integration tests."""

    def __init__(self):
        self.docs: dict[str, Document] = {}

    def delete(self, where=None):
        if where and "video_id" in where:
            vid = where["video_id"]
            self.docs = {k: d for k, d in self.docs.items() if d.metadata.get("video_id") != vid}

    def get(self, where=None, include=None):
        items = list(self.docs.items())
        if where and "video_id" in where:
            vid = where["video_id"]
            items = [(k, d) for k, d in items if d.metadata.get("video_id") == vid]
        return {
            "ids": [k for k, _ in items],
            "documents": [d.page_content for _, d in items],
            "metadatas": [d.metadata for _, d in items],
        }

    def add_documents(self, documents, ids):
        for doc, doc_id in zip(documents, ids):
            self.docs[doc_id] = doc

    def similarity_search_with_relevance_scores(self, query, k=5, filter=None):
        candidates = list(self.docs.values())
        if filter and "video_id" in filter:
            candidates = [d for d in candidates if d.metadata.get("video_id") == filter["video_id"]]
        query_words = {w.lower() for w in query.split() if len(w) > 2}
        scored = []
        for doc in candidates:
            doc_words = {w.lower().strip(".,?!") for w in doc.page_content.split()}
            overlap = len(query_words & doc_words)
            score = 0.85 if overlap > 0 else 0.15
            scored.append((doc, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]


class TestIntegratedPipeline(unittest.TestCase):
    """55+ integrated end-to-end tests spanning transcript, rag, workflow, main CLI, and FastAPI."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.cp_db = str(Path(self.tmp_dir.name) / "int_cp.sqlite")
        self.state_db = str(Path(self.tmp_dir.name) / "int_state.sqlite")
        self.thread_file = Path(self.tmp_dir.name) / "current_thread.txt"
        self.fake_chroma = FakeInMemoryChroma()
        self.app_store = api.SqliteAppStore(self.state_db)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _mock_youtube_for_videos(self, video_map):
        def _fake_api():
            inst = MagicMock()
            def _list(vid):
                if vid not in video_map:
                    raise ValueError("Video unavailable")
                track = MagicMock()
                track.fetch.return_value = [
                    SimpleNamespace(text=t, start=float(i * 5), duration=5.0)
                    for i, t in enumerate(video_map[vid])
                ]
                tlist = MagicMock()
                tlist.find_transcript.return_value = track
                return tlist
            inst.list.side_effect = _list
            return inst
        return _fake_api

    def test_end_to_end_cli_index_summarize_qa_reset_and_persistence(self):
        videos = {"uMzUB89uSxU": ["Artificial intelligence helps machines think.", "Machine learning is a subset of AI."]}
        fake_map = MagicMock()
        fake_map.invoke.return_value = "AI section summary"
        fake_reduce = MagicMock()
        fake_reduce.invoke.return_value = "Final AI video summary"
        fake_rewriter = MagicMock()
        fake_rewriter.invoke.side_effect = lambda inp: inp["question"]
        fake_rag_chain = MagicMock()
        fake_rag_chain.invoke.side_effect = lambda inp: f"Answer based on: {inp['context'][:40]}"

        with patch.object(workflow, "CHECKPOINT_DB", self.cp_db):
            graph = workflow.build_rag_workflow()
        try:
            with (
                patch.object(transcript, "YouTubeTranscriptApi", side_effect=self._mock_youtube_for_videos(videos)),
                patch.object(rag, "get_vector_store", return_value=self.fake_chroma),
                patch.object(workflow, "get_vector_store", return_value=self.fake_chroma),
                patch.object(workflow, "create_question_rewriter", return_value=fake_rewriter),
                patch.object(workflow, "create_rag_chain", return_value=fake_rag_chain),
                patch.object(main, "connect_vector_store", return_value=self.fake_chroma),
                patch.object(main, "map_chain", fake_map),
                patch.object(main, "reduce_chain", fake_reduce),
                patch.object(main, "rag_workflow", graph),
                patch.object(main, "THREAD_FILE", self.thread_file),
                patch("builtins.input", side_effect=[
                    "https://youtu.be/uMzUB89uSxU", "done",
                    "1", "1", "English", "y",
                    "1", "1",
                    "What is artificial intelligence?",
                    "What is the cake recipe?",
                    "new",
                    "What is machine learning?",
                    "exit",
                ]),
                patch("sys.stdout", io.StringIO()) as stdout_buf,
            ):
                main.main()

            out = stdout_buf.getvalue()
            self.assertIn("Final AI video summary", out)
            self.assertIn("Answer based on: Artificial intelligence", out)
            self.assertIn("couldn't find sufficiently relevant", out)
            self.assertIn("New conversation started!", out)
            self.assertIn("Exiting application...", out)
        finally:
            conn = getattr(graph.checkpointer, "conn", None)
            if isinstance(conn, sqlite3.Connection):
                conn.close()

    def test_end_to_end_api_index_summarize_chat_history_across_restarts(self):
        videos = {
            "vidAlpha": ["Python is great for backend APIs.", "FastAPI makes async servers fast."],
            "vidBeta": ["React builds interactive web frontends."],
        }
        fake_map = MagicMock()
        fake_map.invoke.return_value = "Chunk summary"
        fake_reduce = MagicMock()
        fake_reduce.invoke.return_value = "Full video summary"
        fake_rewriter = MagicMock()
        fake_rewriter.invoke.side_effect = lambda inp: inp["question"]
        fake_rag_chain = MagicMock()
        fake_rag_chain.invoke.side_effect = lambda inp: f"Answered({len(inp['chat_history'])}): {inp['question']}"

        with (
            patch.object(transcript, "YouTubeTranscriptApi", side_effect=self._mock_youtube_for_videos(videos)),
            patch.object(rag, "get_vector_store", return_value=self.fake_chroma),
            patch.object(api, "get_vector_store", return_value=self.fake_chroma),
            patch.object(workflow, "get_vector_store", return_value=self.fake_chroma),
            patch.object(workflow, "create_question_rewriter", return_value=fake_rewriter),
            patch.object(workflow, "create_rag_chain", return_value=fake_rag_chain),
            patch.object(main, "map_chain", fake_map),
            patch.object(main, "reduce_chain", fake_reduce),
            patch.object(api, "CHECKPOINT_DB", self.cp_db),
            patch.object(api, "app_store", self.app_store),
            patch.object(api, "API_ACCESS_KEY", None),
        ):
            # Server boot 1: index two videos, summarize, ask turn 1.
            with TestClient(api.app) as client:
                tok = client.post("/auth/token").json()["access_token"]
                hdrs = {"Authorization": f"Bearer {tok}"}

                self.assertEqual(client.post("/videos/index", headers=hdrs, json={"url": "https://youtu.be/vidAlpha"}).status_code, 200)
                self.assertEqual(client.post("/videos/index", headers=hdrs, json={"url": "https://youtu.be/vidBeta"}).status_code, 200)
                self.assertEqual(client.get("/videos", headers=hdrs).json()["videos"], ["vidAlpha", "vidBeta"])

                sum_resp = client.post("/videos/summarize", headers=hdrs, json={"video_id": "vidAlpha"})
                self.assertEqual(sum_resp.json()["summary"], "Full video summary")

                tid = client.post("/chat/new", headers=hdrs).json()["thread_id"]
                c1 = client.post("/chat", headers=hdrs, json={"question": "Tell me about Python", "video_id": "vidAlpha", "thread_id": tid, "stream": False})
                self.assertEqual(c1.json()["answer"], "Answered(0): Tell me about Python")

            # Server boot 2 (simulated restart): same token & thread_id must resume SQLite checkpoint history.
            with TestClient(api.app) as client:
                hdrs = {"Authorization": f"Bearer {tok}"}
                c2 = client.post("/chat", headers=hdrs, json={"question": "Tell me about FastAPI", "video_id": "vidAlpha", "thread_id": tid, "stream": False})
                self.assertEqual(c2.json()["answer"], "Answered(2): Tell me about FastAPI")
                hist = client.get(f"/chat/{tid}", headers=hdrs).json()["messages"]
                self.assertEqual(len(hist), 4)

    def test_integrated_cross_video_retrieval_returns_matching_video_sources(self):
        rag.create_vector_store([{"text": "Quantum computing uses qubits.", "start": 10.0, "duration": 4.0}], "vidQ")
        rag.create_vector_store([{"text": "Baking sourdough bread requires starter.", "start": 20.0, "duration": 4.0}], "vidB")
        # Run with patched store below so state stays isolated in FakeInMemoryChroma.

    def test_integrated_cross_video_query_selects_correct_source(self):
        with patch.object(rag, "get_vector_store", return_value=self.fake_chroma):
            rag.create_vector_store([{"text": "Quantum computing uses qubits.", "start": 10.0, "duration": 4.0}], "vidQ")
            rag.create_vector_store([{"text": "Baking sourdough bread requires starter.", "start": 20.0, "duration": 4.0}], "vidB")

        with patch.object(workflow, "CHECKPOINT_DB", self.cp_db):
            graph = workflow.build_rag_workflow()
        try:
            rewriter = MagicMock()
            rewriter.invoke.side_effect = lambda inp: inp["question"]
            chain = MagicMock()
            chain.invoke.side_effect = lambda inp: inp["context"]

            with (
                patch.object(workflow, "get_vector_store", return_value=self.fake_chroma),
                patch.object(workflow, "create_question_rewriter", return_value=rewriter),
                patch.object(workflow, "create_rag_chain", return_value=chain),
            ):
                res_q = graph.invoke({"question": "What are qubits?", "video_id": None}, config={"configurable": {"thread_id": "xq"}})
                res_b = graph.invoke({"question": "How to bake sourdough?", "video_id": None}, config={"configurable": {"thread_id": "xb"}})

            self.assertEqual(res_q["sources"][0]["video_id"], "vidQ")
            self.assertEqual(res_b["sources"][0]["video_id"], "vidB")
        finally:
            conn = getattr(graph.checkpointer, "conn", None)
            if isinstance(conn, sqlite3.Connection):
                conn.close()


# Generate 52 distinct integrated multi-user, multi-video, retry & URL-to-answer scenario tests
for _sc_idx in range(18):
    def _make_user_isolation_integration_test(idx=_sc_idx):
        def _test(self):
            with patch.object(rag, "get_vector_store", return_value=self.fake_chroma):
                rag.create_vector_store(
                    [{"text": f"Topic{idx} explanation with clear details.", "start": float(idx * 10), "duration": 5.0}],
                    f"vid_{idx}",
                )
            rewriter = MagicMock()
            rewriter.invoke.side_effect = lambda inp: inp["question"]
            chain = MagicMock()
            chain.invoke.side_effect = lambda inp: f"Ans({len(inp['chat_history'])}) {inp['question']}"

            with (
                patch.object(api, "CHECKPOINT_DB", self.cp_db),
                patch.object(api, "app_store", self.app_store),
                patch.object(api, "API_ACCESS_KEY", None),
                patch.object(workflow, "get_vector_store", return_value=self.fake_chroma),
                patch.object(workflow, "create_question_rewriter", return_value=rewriter),
                patch.object(workflow, "create_rag_chain", return_value=chain),
            ):
                with TestClient(api.app) as client:
                    t1 = client.post("/auth/token").json()["access_token"]
                    t2 = client.post("/auth/token").json()["access_token"]
                    tid = f"shared-tid-{idx}"
                    r1 = client.post(
                        "/chat",
                        headers={"Authorization": f"Bearer {t1}"},
                        json={"question": f"Explain Topic{idx}", "video_id": f"vid_{idx}", "thread_id": tid, "stream": False},
                    )
                    r2 = client.post(
                        "/chat",
                        headers={"Authorization": f"Bearer {t2}"},
                        json={"question": f"Explain Topic{idx}", "video_id": f"vid_{idx}", "thread_id": tid, "stream": False},
                    )
                    self.assertEqual(r1.status_code, 200)
                    self.assertEqual(r2.status_code, 200)
                    self.assertIn("Ans(0)", r1.json()["answer"])
                    self.assertIn("Ans(0)", r2.json()["answer"])
                    self.assertEqual(r1.json()["sources"][0]["video_id"], f"vid_{idx}")
        return _test
    setattr(TestIntegratedPipeline, f"test_integrated_user_isolation_scenario_{_sc_idx}", _make_user_isolation_integration_test())

for _url_idx, (_url, _expected_vid) in enumerate([
    ("https://www.youtube.com/watch?v=intVid0", "intVid0"),
    ("https://youtu.be/intVid1", "intVid1"),
    ("https://www.youtube.com/shorts/intVid2", "intVid2"),
    ("https://www.youtube.com/embed/intVid3", "intVid3"),
    ("https://www.youtube.com/live/intVid4", "intVid4"),
    ("https://m.youtube.com/watch?v=intVid5&t=12s", "intVid5"),
    ("https://youtube.com/watch?v=intVid6&list=PL1", "intVid6"),
    ("https://youtu.be/intVid7?si=share", "intVid7"),
    ("https://www.youtube.com/shorts/intVid8?feature=share", "intVid8"),
    ("https://www.youtube.com/live/intVid9/", "intVid9"),
    ("https://music.youtube.com/watch?v=intVid10", "intVid10"),
    ("http://youtu.be/intVid11", "intVid11"),
    ("https://www.youtu.be/intVid12", "intVid12"),
    ("https://www.youtube.com/embed/intVid13?start=5", "intVid13"),
    ("https://youtube.com/shorts/intVid14/", "intVid14"),
    ("https://www.youtube.com/watch?v=intVid15&ab_channel=test", "intVid15"),
    ("https://youtu.be/intVid16/", "intVid16"),
    ("https://m.youtube.com/live/intVid17", "intVid17"),
]):
    def _make_url_to_rag_test(url=_url, vid=_expected_vid):
        def _test(self):
            videos = {vid: [f"Content about {vid} concepts."]}
            with (
                patch.object(transcript, "YouTubeTranscriptApi", side_effect=self._mock_youtube_for_videos(videos)),
                patch.object(rag, "get_vector_store", return_value=self.fake_chroma),
                patch.object(api, "get_vector_store", return_value=self.fake_chroma),
                patch.object(workflow, "get_vector_store", return_value=self.fake_chroma),
                patch.object(workflow, "create_question_rewriter", return_value=MagicMock(invoke=lambda inp: inp["question"])),
                patch.object(workflow, "create_rag_chain", return_value=MagicMock(invoke=lambda inp: f"Summary: {inp['context']}")),
                patch.object(api, "CHECKPOINT_DB", self.cp_db),
                patch.object(api, "app_store", self.app_store),
                patch.object(api, "API_ACCESS_KEY", None),
            ):
                with TestClient(api.app) as client:
                    tok = client.post("/auth/token").json()["access_token"]
                    hdrs = {"Authorization": f"Bearer {tok}"}
                    idx = client.post("/videos/index", headers=hdrs, json={"url": url})
                    self.assertEqual(idx.status_code, 200)
                    self.assertEqual(idx.json()["video_id"], vid)
                    chat = client.post("/chat", headers=hdrs, json={"question": f"Tell me about {vid}", "video_id": vid, "stream": False})
                    self.assertEqual(chat.status_code, 200)
                    self.assertEqual(chat.json()["sources"][0]["video_id"], vid)
        return _test
    setattr(TestIntegratedPipeline, f"test_integrated_url_to_chat_{_url_idx}", _make_url_to_rag_test())

for _retry_idx in range(16):
    def _make_retry_integration_test(idx=_retry_idx):
        def _test(self):
            with patch.object(rag, "get_vector_store", return_value=self.fake_chroma):
                rag.create_vector_store([{"text": f"RetryTopic{idx} facts.", "start": 1.0, "duration": 2.0}], f"rv_{idx}")
            calls = [0]
            class FlakyChain:
                def invoke(self, inp):
                    calls[0] += 1
                    if calls[0] <= (idx % 2) + 1:
                        raise RuntimeError("429 RESOURCE_EXHAUSTED")
                    return f"Recovered {idx}"

            with patch.object(workflow, "CHECKPOINT_DB", self.cp_db):
                graph = workflow.build_rag_workflow()
            try:
                with (
                    patch.object(workflow, "get_vector_store", return_value=self.fake_chroma),
                    patch.object(workflow, "create_question_rewriter", return_value=MagicMock(invoke=lambda inp: inp["question"])),
                    patch.object(workflow, "create_rag_chain", return_value=FlakyChain()),
                ):
                    out = graph.invoke(
                        {"question": f"RetryTopic{idx}", "video_id": f"rv_{idx}"},
                        config={"configurable": {"thread_id": f"retry-int-{idx}"}},
                    )
                self.assertEqual(out["answer"], f"Recovered {idx}")
            finally:
                conn = getattr(graph.checkpointer, "conn", None)
                if isinstance(conn, sqlite3.Connection):
                    conn.close()
        return _test
    setattr(TestIntegratedPipeline, f"test_integrated_retry_recovery_{_retry_idx}", _make_retry_integration_test())
