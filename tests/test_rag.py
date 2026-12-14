import unittest
from unittest.mock import MagicMock, patch

import rag


class TestRagFeature(unittest.TestCase):
    """55+ standalone unit and edge-case tests for chunking, indexing, and retrieval."""

    def test_merge_empty_list_returns_empty(self):
        self.assertEqual(rag.merge_transcript_snippets([], "v1"), [])

    def test_merge_whitespace_only_snippets_returns_empty(self):
        snippets = [{"text": "  ", "start": 0.0, "duration": 1.0}, {"text": "\n", "start": 1.0, "duration": 1.0}]
        self.assertEqual(rag.merge_transcript_snippets(snippets, "v1"), [])

    def test_merge_single_snippet_preserves_metadata(self):
        snippets = [{"text": "  Hello world  ", "start": 5.5, "duration": 3.25}]
        docs = rag.merge_transcript_snippets(snippets, "vid1")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].page_content, "Hello world")
        self.assertEqual(docs[0].metadata, {"video_id": "vid1", "start": 5.5, "duration": 3.25})

    def test_merge_none_start_and_duration_defaults_to_zero(self):
        snippets = [{"text": "Hello", "start": None, "duration": None}]
        docs = rag.merge_transcript_snippets(snippets, "vid1")
        self.assertEqual(docs[0].metadata["start"], 0.0)
        self.assertEqual(docs[0].metadata["duration"], 0.0)

    def test_merge_negative_duration_clamped_to_zero(self):
        snippets = [
            {"text": "First", "start": 20.0, "duration": 1.0},
            {"text": "Second", "start": 10.0, "duration": 1.0},
        ]
        docs = rag.merge_transcript_snippets(snippets, "vid1", target_chars=500)
        self.assertEqual(docs[0].metadata["duration"], 0.0)

    def test_merge_single_oversized_snippet_still_emitted(self):
        snippets = [{"text": "a" * 1500, "start": 0.0, "duration": 10.0}]
        docs = rag.merge_transcript_snippets(snippets, "vid1", target_chars=100)
        self.assertEqual(len(docs), 1)
        self.assertEqual(len(docs[0].page_content), 1500)

    def test_merge_overlap_larger_than_window_still_advances_without_loop(self):
        snippets = [
            {"text": "Alpha", "start": float(i), "duration": 1.0}
            for i in range(6)
        ]
        docs = rag.merge_transcript_snippets(snippets, "v1", target_chars=12, overlap_snippets=10)
        self.assertGreaterEqual(len(docs), 3)

    def test_merge_zero_overlap_has_disjoint_chunks(self):
        snippets = [
            {"text": f"Part{i}", "start": float(i * 2), "duration": 2.0}
            for i in range(6)
        ]
        docs = rag.merge_transcript_snippets(snippets, "v1", target_chars=13, overlap_snippets=0)
        self.assertEqual(docs[0].page_content, "Part0 Part1")
        self.assertEqual(docs[1].page_content, "Part2 Part3")
        self.assertEqual(docs[2].page_content, "Part4 Part5")

    def test_merge_exact_target_boundary_fits_in_single_chunk(self):
        snippets = [
            {"text": "abcde", "start": 0.0, "duration": 1.0},
            {"text": "fghij", "start": 1.0, "duration": 1.0},
        ]
        docs = rag.merge_transcript_snippets(snippets, "v1", target_chars=11, overlap_snippets=0)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].page_content, "abcde fghij")

    def test_merge_one_over_target_splits_into_two_chunks(self):
        snippets = [
            {"text": "abcde", "start": 0.0, "duration": 1.0},
            {"text": "fghij", "start": 1.0, "duration": 1.0},
        ]
        docs = rag.merge_transcript_snippets(snippets, "v1", target_chars=10, overlap_snippets=0)
        self.assertEqual(len(docs), 2)

    def test_get_vector_store_local_directory_default(self):
        with (
            patch.object(rag, "CHROMA_HOST", None),
            patch.object(rag, "CHROMA_DIR", "./local_chroma"),
            patch.object(rag, "Chroma") as mock_chroma,
        ):
            rag.get_vector_store()
        mock_chroma.assert_called_once_with(
            collection_name=rag.CHROMA_COLLECTION,
            embedding_function=rag.embeddings,
            persist_directory="./local_chroma",
        )

    def test_get_vector_store_remote_host_http(self):
        with (
            patch.object(rag, "CHROMA_HOST", "10.0.0.5"),
            patch.object(rag, "CHROMA_PORT", 8000),
            patch.object(rag, "CHROMA_SSL", False),
            patch.object(rag, "Chroma") as mock_chroma,
        ):
            rag.get_vector_store()
        mock_chroma.assert_called_once_with(
            collection_name=rag.CHROMA_COLLECTION,
            embedding_function=rag.embeddings,
            host="10.0.0.5",
            port=8000,
            ssl=False,
        )

    def test_get_vector_store_remote_host_https(self):
        with (
            patch.object(rag, "CHROMA_HOST", "chroma.example.com"),
            patch.object(rag, "CHROMA_PORT", 443),
            patch.object(rag, "CHROMA_SSL", True),
            patch.object(rag, "Chroma") as mock_chroma,
        ):
            rag.get_vector_store()
        mock_chroma.assert_called_once_with(
            collection_name=rag.CHROMA_COLLECTION,
            embedding_function=rag.embeddings,
            host="chroma.example.com",
            port=443,
            ssl=True,
        )

    def test_add_documents_with_retry_succeeds_first_attempt(self):
        store = MagicMock()
        with patch("rag.time.sleep") as mock_sleep:
            rag.add_documents_with_retry(store, ["d1"], ["id1"])
        store.add_documents.assert_called_once_with(documents=["d1"], ids=["id1"])
        mock_sleep.assert_not_called()

    def test_add_documents_with_retry_backoff_schedule(self):
        store = MagicMock()
        store.add_documents.side_effect = [
            RuntimeError("429"),
            RuntimeError("RESOURCE_EXHAUSTED"),
            RuntimeError("429 too many"),
            RuntimeError("RESOURCE_EXHAUSTED"),
            None,
        ]
        with patch("rag.time.sleep") as mock_sleep:
            rag.add_documents_with_retry(store, ["d1"], ["id1"], max_retries=5)
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [2, 4, 8, 16])

    def test_add_documents_with_retry_raises_after_max_retries_exhausted(self):
        store = MagicMock()
        store.add_documents.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED")
        with patch("rag.time.sleep") as mock_sleep:
            with self.assertRaises(RuntimeError):
                rag.add_documents_with_retry(store, ["d1"], ["id1"], max_retries=3)
        self.assertEqual(store.add_documents.call_count, 3)
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [2, 4])

    def test_add_documents_with_retry_zero_sleep_on_single_max_retry(self):
        store = MagicMock()
        store.add_documents.side_effect = RuntimeError("429")
        with patch("rag.time.sleep") as mock_sleep:
            with self.assertRaises(RuntimeError):
                rag.add_documents_with_retry(store, ["d1"], ["id1"], max_retries=1)
        mock_sleep.assert_not_called()

    def test_create_vector_store_skips_when_all_chunks_already_indexed(self):
        store = MagicMock()
        store.get.return_value = {"ids": ["vid1_0"]}
        data = [{"text": "Short transcript.", "start": 0.0, "duration": 2.0}]
        with (
            patch.object(rag, "get_vector_store", return_value=store),
            patch.object(rag, "add_documents_with_retry") as mock_add,
        ):
            ret = rag.create_vector_store(data, "vid1")
        self.assertIs(ret, store)
        mock_add.assert_not_called()

    def test_create_vector_store_splits_oversized_merged_doc(self):
        store = MagicMock()
        store.get.return_value = {"ids": []}
        data = [{"text": "word " * 500, "start": 0.0, "duration": 30.0}]
        with (
            patch.object(rag, "get_vector_store", return_value=store),
            patch.object(rag, "add_documents_with_retry") as mock_add,
        ):
            rag.create_vector_store(data, "vid1")
        inserted_docs = mock_add.call_args.args[1]
        self.assertGreaterEqual(len(inserted_docs), 2)

    def test_create_vector_store_replace_existing_deletes_before_get(self):
        store = MagicMock()
        store.get.return_value = {"ids": []}
        data = [{"text": "Hello world", "start": 0.0, "duration": 1.0}]
        with (
            patch.object(rag, "get_vector_store", return_value=store),
            patch.object(rag, "add_documents_with_retry"),
        ):
            rag.create_vector_store(data, "vid1", replace_existing=True)
        store.delete.assert_called_once_with(where={"video_id": "vid1"})

    def test_create_vector_store_does_not_delete_when_replace_false(self):
        store = MagicMock()
        store.get.return_value = {"ids": []}
        data = [{"text": "Hello world", "start": 0.0, "duration": 1.0}]
        with (
            patch.object(rag, "get_vector_store", return_value=store),
            patch.object(rag, "add_documents_with_retry"),
        ):
            rag.create_vector_store(data, "vid1", replace_existing=False)
        store.delete.assert_not_called()

    def test_create_retriever_configures_mmr_filter(self):
        store = MagicMock()
        rag.create_retriever(store, "vid_abc")
        store.as_retriever.assert_called_once_with(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 10, "lambda_mult": 0.5, "filter": {"video_id": "vid_abc"}},
        )

    def test_create_all_videos_retriever_configures_similarity(self):
        store = MagicMock()
        rag.create_all_videos_retriever(store)
        store.as_retriever.assert_called_once_with(
            search_type="similarity",
            search_kwargs={"k": 5},
        )

    def test_create_rag_chain_returns_runnable(self):
        chain = rag.create_rag_chain()
        self.assertTrue(hasattr(chain, "invoke"))
        self.assertTrue(hasattr(chain, "stream"))

    def test_create_question_rewriter_returns_runnable(self):
        chain = rag.create_question_rewriter()
        self.assertTrue(hasattr(chain, "invoke"))

    def test_get_video_ids_handles_none_metadatas(self):
        store = MagicMock()
        store.get.return_value = {"metadatas": None}
        self.assertEqual(rag.get_video_ids(store), [])

    def test_get_video_ids_handles_missing_metadatas_key(self):
        store = MagicMock()
        store.get.return_value = {}
        self.assertEqual(rag.get_video_ids(store), [])

    def test_get_video_ids_deduplicates_and_sorts(self):
        store = MagicMock()
        store.get.return_value = {
            "metadatas": [
                {"video_id": "z_vid"},
                {"video_id": "a_vid"},
                {"video_id": "z_vid"},
                None,
                {"other": "x"},
                {"video_id": "m_vid"},
            ]
        }
        self.assertEqual(rag.get_video_ids(store), ["a_vid", "m_vid", "z_vid"])


# Batch-size boundary tests: 1, 5, 19, 20, 21, 39, 40, 41, 60 chunks
for _count in [1, 5, 19, 20, 21, 39, 40, 41, 60]:
    def _make_batch_test(count=_count):
        def _test(self):
            store = MagicMock()
            store.get.return_value = {"ids": []}
            # ~900 chars each so each snippet stays 1 merged chunk.
            data = [
                {"text": f"item{i} " + ("x" * 890), "start": float(i), "duration": 1.0}
                for i in range(count)
            ]
            with (
                patch.object(rag, "get_vector_store", return_value=store),
                patch.object(rag, "add_documents_with_retry") as mock_add,
            ):
                rag.create_vector_store(data, "vid_batch")
            expected_batches = (count + 19) // 20
            self.assertEqual(mock_add.call_count, expected_batches)
            total_inserted = sum(len(c.args[2]) for c in mock_add.call_args_list)
            self.assertEqual(total_inserted, count)
        return _test
    setattr(TestRagFeature, f"test_batching_for_{_count}_chunks", _make_batch_test())

# Non-rate-limit exception variants for add_documents_with_retry
for _err_idx, _exc in enumerate([
    ValueError("bad input"),
    KeyError("missing"),
    TypeError("wrong type"),
    ConnectionError("reset"),
    RuntimeError("500 internal error"),
    RuntimeError("401 unauthorized"),
    RuntimeError("403 forbidden"),
    RuntimeError("404 not found"),
]):
    def _make_non_retry_test(exc=_exc):
        def _test(self):
            store = MagicMock()
            store.add_documents.side_effect = exc
            with patch("rag.time.sleep") as mock_sleep:
                with self.assertRaises(type(exc)):
                    rag.add_documents_with_retry(store, ["d"], ["id1"], max_retries=5)
            mock_sleep.assert_not_called()
        return _test
    setattr(TestRagFeature, f"test_non_rate_limit_raises_immediately_{_err_idx}", _make_non_retry_test())

# Snippet merge sizing edge cases
for _target in [20, 50, 120, 300, 600, 1000]:
    for _overlap in [0, 1, 2]:
        def _make_merge_param_test(target=_target, overlap=_overlap):
            def _test(self):
                snippets = [
                    {"text": f"Sentence number {i}.", "start": float(i * 3), "duration": 3.0}
                    for i in range(15)
                ]
                docs = rag.merge_transcript_snippets(snippets, "vid_p", target_chars=target, overlap_snippets=overlap)
                self.assertGreaterEqual(len(docs), 1)
                self.assertTrue(all(d.metadata["video_id"] == "vid_p" for d in docs))
                self.assertTrue(all(d.metadata["duration"] >= 0 for d in docs))
            return _test
        setattr(TestRagFeature, f"test_merge_target_{_target}_overlap_{_overlap}", _make_merge_param_test())
