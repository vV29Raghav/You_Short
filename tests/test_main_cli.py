import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import main


class TestMainCLIFeature(unittest.TestCase):
    """55+ standalone unit and edge-case tests for summarization and CLI orchestration."""

    def test_summarize_transcript_rejects_empty_list(self):
        with self.assertRaisesRegex(ValueError, "Transcript is empty"):
            main.summarize_transcript([], "English")

    def test_summarize_transcript_rejects_whitespace_only(self):
        with self.assertRaisesRegex(ValueError, "Transcript is empty"):
            main.summarize_transcript([{"text": "   \n  ", "start": 0.0, "duration": 1.0}], "English")

    def test_summarize_transcript_single_chunk_calls_map_once_and_reduce_once(self):
        fake_map = MagicMock()
        fake_map.invoke.return_value = "S1"
        fake_reduce = MagicMock()
        fake_reduce.invoke.return_value = "Final"
        with patch.object(main, "map_chain", fake_map), patch.object(main, "reduce_chain", fake_reduce):
            res = main.summarize_transcript([{"text": "Hello AI", "start": 0.0, "duration": 2.0}], "Hindi")
        self.assertEqual(res, "Final")
        fake_map.invoke.assert_called_once_with({"chunk": "Hello AI", "language": "Hindi"})
        fake_reduce.invoke.assert_called_once_with({"summaries": "S1", "language": "Hindi"})

    def test_summarize_transcript_multi_chunk_combines_sections(self):
        fake_map = MagicMock()
        fake_map.invoke.side_effect = ["Part A", "Part B", "Part C"]
        fake_reduce = MagicMock()
        fake_reduce.invoke.return_value = "Combined"
        long_text = ("Artificial intelligence word " * 300).strip()
        with patch.object(main, "map_chain", fake_map), patch.object(main, "reduce_chain", fake_reduce):
            res = main.summarize_transcript([{"text": long_text, "start": 0.0, "duration": 60.0}], "English")
        self.assertEqual(res, "Combined")
        self.assertGreaterEqual(fake_map.invoke.call_count, 2)

    def test_connect_vector_store_delegates_to_rag(self):
        sentinel = object()
        with patch.object(main, "get_vector_store", return_value=sentinel):
            self.assertIs(main.connect_vector_store(), sentinel)

    def test_index_videos_from_input_immediate_done_returns_none(self):
        with patch("builtins.input", side_effect=["done"]):
            self.assertIsNone(main.index_videos_from_input())

    def test_index_videos_from_input_DONE_case_insensitive(self):
        with patch("builtins.input", side_effect=["DONE"]):
            self.assertIsNone(main.index_videos_from_input())

    def test_index_videos_from_input_skips_blank_then_processes_valid_and_caches(self):
        fake_store = MagicMock()
        cache = {}
        transcript_data = [{"text": "AI", "start": 0.0, "duration": 1.0}]
        with (
            patch("builtins.input", side_effect=["   ", "https://youtu.be/uMzUB89uSxU", "done"]),
            patch.object(main, "get_transcript", return_value=transcript_data),
            patch.object(main, "create_vector_store", return_value=fake_store),
            patch("sys.stdout", io.StringIO()),
        ):
            res = main.index_videos_from_input(cache)
        self.assertIs(res, fake_store)
        self.assertIn("uMzUB89uSxU", cache)

    def test_index_videos_from_input_handles_errors_and_continues(self):
        buf = io.StringIO()
        with (
            patch("builtins.input", side_effect=["https://example.com/bad", "done"]),
            patch("sys.stdout", buf),
        ):
            res = main.index_videos_from_input()
        self.assertIsNone(res)
        self.assertIn("Something went wrong:", buf.getvalue())

    def test_load_transcript_for_video_uses_cache_first(self):
        cached = [{"text": "From cache", "start": 0.0, "duration": 1.0}]
        with patch.object(main, "get_transcript") as mock_gt:
            res = main.load_transcript_for_video(MagicMock(), "v1", {"v1": cached})
        self.assertEqual(res, cached)
        mock_gt.assert_not_called()

    def test_load_transcript_for_video_fetches_youtube_when_uncached(self):
        yt = [{"text": "From YT", "start": 0.0, "duration": 1.0}]
        with patch.object(main, "get_transcript", return_value=yt):
            res = main.load_transcript_for_video(MagicMock(), "v1", {})
        self.assertEqual(res, yt)

    def test_load_transcript_for_video_sorts_chromadb_chunks_numerically(self):
        store = MagicMock()
        store.get.return_value = {
            "ids": ["v1_10", "v1_2", "v1_0", "v1_1"],
            "documents": ["ten", "two", "zero", "one"],
            "metadatas": [
                {"start": 10.0, "duration": 1.0},
                {"start": 2.0, "duration": 1.0},
                {"start": 0.0, "duration": 1.0},
                {"start": 1.0, "duration": 1.0},
            ],
        }
        with patch.object(main, "get_transcript", side_effect=RuntimeError("offline")):
            chunks = main.load_transcript_for_video(store, "v1")
        self.assertEqual([c["text"] for c in chunks], ["zero", "one", "two", "ten"])

    def test_load_transcript_for_video_sorts_equal_start_by_id_suffix(self):
        store = MagicMock()
        store.get.return_value = {
            "ids": ["v1_10", "v1_2", "v1_1"],
            "documents": ["ten", "two", "one"],
            "metadatas": [{"start": 0.0}, {"start": 0.0}, {"start": 0.0}],
        }
        with patch.object(main, "get_transcript", side_effect=RuntimeError("offline")):
            chunks = main.load_transcript_for_video(store, "v1")
        self.assertEqual([c["text"] for c in chunks], ["one", "two", "ten"])

    def test_load_transcript_for_video_raises_when_chroma_also_empty(self):
        store = MagicMock()
        store.get.return_value = {"ids": [], "documents": [], "metadatas": []}
        with patch.object(main, "get_transcript", side_effect=RuntimeError("offline")):
            with self.assertRaisesRegex(ValueError, "No transcript found"):
                main.load_transcript_for_video(store, "v_missing")

    def test_run_summarization_flow_aborts_on_invalid_video_selection(self):
        with (
            patch("builtins.input", side_effect=["99"]),
            patch.object(main, "summarize_transcript") as mock_sum,
            patch("sys.stdout", io.StringIO()),
        ):
            main.run_summarization_flow(MagicMock(), ["v1"])
        mock_sum.assert_not_called()

    def test_run_summarization_flow_logs_errors_gracefully(self):
        buf = io.StringIO()
        with (
            patch("builtins.input", side_effect=["1", "Spanish"]),
            patch.object(main, "load_transcript_for_video", side_effect=RuntimeError("boom")),
            patch("sys.stdout", buf),
            self.assertLogs(level="ERROR") as logs,
        ):
            main.run_summarization_flow(MagicMock(), ["v1"])
        self.assertTrue(any("Summarization failed" in l for l in logs.output))
        self.assertIn("Something went wrong while generating the summary.", buf.getvalue())

    def test_display_sources_empty_prints_no_relevant_sources(self):
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            main.display_sources([])
        self.assertIn("No relevant sources found.", buf.getvalue())

    def test_display_sources_formats_minutes_seconds_and_truncates_content(self):
        buf = io.StringIO()
        sources = [{
            "video_id": "v1",
            "start_time": 3665.0,
            "duration": 10.0,
            "url": "https://www.youtube.com/watch?v=v1&t=3665s",
            "content": "x" * 700,
        }]
        with patch("sys.stdout", buf):
            main.display_sources(sources)
        out = buf.getvalue()
        self.assertIn("Timestamp: 61:05", out)
        self.assertIn("x" * 500, out)
        self.assertNotIn("x" * 501, out)

    def test_ask_question_streams_str_and_list_tokens(self):
        fake_wf = MagicMock()
        fake_wf.stream.return_value = [
            ("messages", (SimpleNamespace(content="Hello "), {"langgraph_node": "generate_answer"})),
            ("messages", (SimpleNamespace(content=[{"type": "text", "text": "world!"}]), {"langgraph_node": "generate_answer"})),
            ("messages", (SimpleNamespace(content="ignored"), {"langgraph_node": "rewrite_question"})),
            ("updates", {"create_sources": {"sources": []}}),
        ]
        buf = io.StringIO()
        with patch.object(main, "rag_workflow", fake_wf), patch("sys.stdout", buf):
            main.ask_question("Hi", "v1", {"configurable": {"thread_id": "t"}})
        out = buf.getvalue()
        self.assertIn("Hello world!", out)
        self.assertNotIn("ignored", out)

    def test_ask_question_prints_fallback_when_no_tokens_streamed(self):
        fake_wf = MagicMock()
        fake_wf.stream.return_value = [
            ("updates", {"fallback": {"answer": "Fallback text", "sources": []}}),
        ]
        buf = io.StringIO()
        with patch.object(main, "rag_workflow", fake_wf), patch("sys.stdout", buf):
            main.ask_question("Hi", "v1", {"configurable": {"thread_id": "t"}})
        self.assertIn("Fallback text", buf.getvalue())

    def test_run_qa_loop_skips_blank_questions_and_handles_exit_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            tfile = Path(tmp) / "thread.txt"
            fake_wf = MagicMock()
            buf = io.StringIO()
            with (
                patch.object(main, "THREAD_FILE", tfile),
                patch.object(main, "rag_workflow", fake_wf),
                patch("builtins.input", side_effect=["", "   ", "EXIT"]),
                patch("sys.stdout", buf),
            ):
                main.run_qa_loop("v1")
            fake_wf.stream.assert_not_called()
            self.assertIn("Please enter a question.", buf.getvalue())
            self.assertIn("Exiting application...", buf.getvalue())

    def test_run_qa_loop_new_rotates_thread_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tfile = Path(tmp) / "thread.txt"
            buf = io.StringIO()
            with (
                patch.object(main, "THREAD_FILE", tfile),
                patch("builtins.input", side_effect=["new", "exit"]),
                patch("sys.stdout", buf),
            ):
                main.run_qa_loop("v1")
            first_tid = tfile.read_text().strip()
            self.assertTrue(first_tid)
            self.assertIn("New conversation started!", buf.getvalue())

    def test_main_exits_when_no_videos_indexed(self):
        store = MagicMock()
        buf = io.StringIO()
        with (
            patch.object(main, "index_videos_from_input", return_value=store),
            patch.object(main, "get_video_ids", return_value=[]),
            patch("sys.stdout", buf),
        ):
            main.main()
        self.assertIn("No indexed videos found.", buf.getvalue())

    def test_main_invalid_mode_exits_cleanly(self):
        store = MagicMock()
        buf = io.StringIO()
        with (
            patch.object(main, "index_videos_from_input", return_value=store),
            patch.object(main, "get_video_ids", return_value=["v1"]),
            patch("builtins.input", side_effect=["9"]),
            patch("sys.stdout", buf),
        ):
            main.main()
        self.assertIn("Invalid choice.", buf.getvalue())

    def test_main_summarize_then_continue_to_qa(self):
        store = MagicMock()
        with (
            patch.object(main, "index_videos_from_input", return_value=store),
            patch.object(main, "get_video_ids", return_value=["v1"]),
            patch.object(main, "run_summarization_flow") as mock_sum,
            patch.object(main, "select_video_scope", return_value=(True, "v1")) as mock_scope,
            patch.object(main, "run_qa_loop") as mock_qa,
            patch("builtins.input", side_effect=["1", "y"]),
        ):
            main.main()
        mock_sum.assert_called_once()
        mock_scope.assert_called_once_with(["v1"])
        mock_qa.assert_called_once_with("v1")

    def test_main_mode_2_launches_qa_directly(self):
        store = MagicMock()
        with (
            patch.object(main, "index_videos_from_input", return_value=None),
            patch.object(main, "connect_vector_store", return_value=store),
            patch.object(main, "get_video_ids", return_value=["v1"]),
            patch.object(main, "select_video_scope", return_value=(True, None)),
            patch.object(main, "run_qa_loop") as mock_qa,
            patch("builtins.input", side_effect=["2"]),
            patch("sys.stdout", io.StringIO()),
        ):
            main.main()
        mock_qa.assert_called_once_with(None)


# Matrix tests for select_single_video across valid & invalid inputs
for _sel_idx, (_inp, _videos, _expected) in enumerate([
    ("1", ["v1", "v2", "v3"], "v1"),
    ("2", ["v1", "v2", "v3"], "v2"),
    ("3", ["v1", "v2", "v3"], "v3"),
    ("0", ["v1", "v2", "v3"], None),
    ("-1", ["v1", "v2", "v3"], None),
    ("4", ["v1", "v2", "v3"], None),
    ("99", ["v1"], None),
    ("abc", ["v1", "v2"], None),
    ("", ["v1", "v2"], None),
    ("1.5", ["v1", "v2"], None),
]):
    def _make_select_single_test(inp=_inp, videos=_videos, expected=_expected):
        def _test(self):
            with patch("builtins.input", side_effect=[inp]), patch("sys.stdout", io.StringIO()):
                self.assertEqual(main.select_single_video(videos), expected)
        return _test
    setattr(TestMainCLIFeature, f"test_select_single_video_case_{_sel_idx}", _make_select_single_test())

# Matrix tests for select_video_scope
for _scope_idx, (_inputs, _expected) in enumerate([
    (["2"], (True, None)),
    (["1", "1"], (True, "v1")),
    (["1", "2"], (True, "v2")),
    (["1", "0"], (False, None)),
    (["1", "9"], (False, None)),
    (["1", "bad"], (False, None)),
    (["3"], (False, None)),
    ([""], (False, None)),
    (["abc"], (False, None)),
]):
    def _make_scope_test(inputs=_inputs, expected=_expected):
        def _test(self):
            with patch("builtins.input", side_effect=inputs), patch("sys.stdout", io.StringIO()):
                self.assertEqual(main.select_video_scope(["v1", "v2"]), expected)
        return _test
    setattr(TestMainCLIFeature, f"test_select_video_scope_case_{_scope_idx}", _make_scope_test())

# Matrix tests for summarization across languages and chunk sizes
for _lang in ["English", "Hindi", "Spanish", "French", "German", "Japanese", "Tamil", "Arabic"]:
    def _make_lang_test(lang=_lang):
        def _test(self):
            fake_map = MagicMock()
            fake_map.invoke.return_value = f"chunk-{lang}"
            fake_reduce = MagicMock()
            fake_reduce.invoke.return_value = f"final-{lang}"
            with patch.object(main, "map_chain", fake_map), patch.object(main, "reduce_chain", fake_reduce):
                out = main.summarize_transcript([{"text": "Topic", "start": 0.0, "duration": 1.0}], lang)
            self.assertEqual(out, f"final-{lang}")
        return _test
    setattr(TestMainCLIFeature, f"test_summarize_language_{_lang.lower()}", _make_lang_test())

# Thread file edge cases
for _t_idx, _content in enumerate(["", "   ", "\n\t\n", "existing-thread-123", "existing-with-spaces\n"]):
    def _make_thread_test(content=_content):
        def _test(self):
            with tempfile.TemporaryDirectory() as tmp:
                tfile = Path(tmp) / "current_thread.txt"
                tfile.write_text(content)
                with patch.object(main, "THREAD_FILE", tfile):
                    tid = main.load_or_create_thread_id()
                if content.strip():
                    self.assertEqual(tid, content.strip())
                else:
                    self.assertTrue(len(tid) > 10)
                    self.assertEqual(tfile.read_text().strip(), tid)
        return _test
    setattr(TestMainCLIFeature, f"test_thread_file_edge_{_t_idx}", _make_thread_test())
