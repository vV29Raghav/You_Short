import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from youtube_transcript_api import NoTranscriptFound, TranscriptsDisabled, VideoUnavailable

import api
import workflow


class TestApiFeature(unittest.TestCase):
    """60+ standalone unit and edge-case tests for FastAPI security, rate limiting, jobs, and routes."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.cp_db = str(Path(self.tmp_dir.name) / "api_cp.sqlite")
        self.state_db = str(Path(self.tmp_dir.name) / "api_state.sqlite")
        self.store = api.SqliteAppStore(self.state_db)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_create_and_verify_access_token_roundtrip(self):
        token = api.create_access_token("user_42", ttl_seconds=120)
        self.assertEqual(api.verify_access_token(token), "user_42")

    def test_verify_access_token_rejects_expired_token(self):
        token = api.create_access_token("user_42", ttl_seconds=-10)
        with self.assertRaises(HTTPException) as ctx:
            api.verify_access_token(token)
        self.assertEqual(ctx.exception.status_code, 401)

    def test_verify_access_token_rejects_empty_subject(self):
        token = api.create_access_token("   ", ttl_seconds=60)
        with self.assertRaises(HTTPException) as ctx:
            api.verify_access_token(token)
        self.assertEqual(ctx.exception.status_code, 401)

    def test_verify_access_token_rejects_tampered_payload(self):
        token = api.create_access_token("alice")
        _, sig = token.split(".", 1)
        fake_payload = api._b64_encode(b'{"sub":"admin","exp":9999999999}')
        with self.assertRaises(HTTPException):
            api.verify_access_token(f"{fake_payload}.{sig}")

    def test_verify_access_token_rejects_tampered_signature(self):
        token = api.create_access_token("alice")
        payload, sig = token.split(".", 1)
        flipped = ("A" if sig[0] != "A" else "B") + sig[1:]
        with self.assertRaises(HTTPException):
            api.verify_access_token(f"{payload}.{flipped}")

    def test_client_ip_ignores_xff_when_trust_proxy_disabled(self):
        req = SimpleNamespace(
            headers={"x-forwarded-for": "1.2.3.4, 5.6.7.8"},
            client=SimpleNamespace(host="127.0.0.1"),
        )
        with patch.dict("os.environ", {"TRUST_PROXY_HEADERS": "false"}):
            self.assertEqual(api._client_ip(req), "127.0.0.1")

    def test_client_ip_uses_first_xff_when_trust_proxy_enabled(self):
        req = SimpleNamespace(
            headers={"x-forwarded-for": "203.0.113.5, 10.0.0.1"},
            client=SimpleNamespace(host="10.0.0.1"),
        )
        with patch.dict("os.environ", {"TRUST_PROXY_HEADERS": "true"}):
            self.assertEqual(api._client_ip(req), "203.0.113.5")

    def test_client_ip_falls_back_when_xff_first_entry_blank(self):
        req = SimpleNamespace(
            headers={"x-forwarded-for": " , 10.0.0.1"},
            client=SimpleNamespace(host="10.0.0.2"),
        )
        with patch.dict("os.environ", {"TRUST_PROXY_HEADERS": "true"}):
            self.assertEqual(api._client_ip(req), "10.0.0.2")

    def test_client_ip_unknown_when_client_none(self):
        req = SimpleNamespace(headers={}, client=None)
        with patch.dict("os.environ", {"TRUST_PROXY_HEADERS": "false"}):
            self.assertEqual(api._client_ip(req), "unknown")

    def test_sqlite_rate_limit_allows_up_to_limit_and_blocks_next(self):
        for _ in range(3):
            self.store.check_rate_limit("k1", max_requests=3)
        with self.assertRaises(HTTPException) as ctx:
            self.store.check_rate_limit("k1", max_requests=3)
        self.assertEqual(ctx.exception.status_code, 429)

    def test_sqlite_rate_limit_disabled_when_zero_or_negative(self):
        for _ in range(10):
            self.store.check_rate_limit("k2", max_requests=0)
            self.store.check_rate_limit("k3", max_requests=-1)

    def test_sqlite_rate_limit_separates_distinct_keys(self):
        self.store.check_rate_limit("userA", max_requests=1)
        self.store.check_rate_limit("userB", max_requests=1)
        with self.assertRaises(HTTPException):
            self.store.check_rate_limit("userA", max_requests=1)

    def test_sqlite_rate_limit_expires_old_entries_after_window(self):
        with self.store._connect() as conn:
            conn.execute("INSERT INTO rate_limits (client_key, ts) VALUES (?, ?)", ("old_user", time.time() - 120))
            conn.commit()
            conn.close()
        self.store.check_rate_limit("old_user", max_requests=1)

    def test_sqlite_job_lifecycle_and_owner_isolation(self):
        jid = self.store.create_job("alice", "summarize")
        self.assertEqual(self.store.get_job(jid, "alice")["status"], "queued")
        self.assertIsNone(self.store.get_job(jid, "bob"))

        self.store.update_job(jid, "running")
        self.assertEqual(self.store.get_job(jid, "alice")["status"], "running")

        self.store.update_job(jid, "completed", result={"summary": "ok"})
        job = self.store.get_job(jid, "alice")
        self.assertEqual(job["status"], "completed")
        self.assertEqual(job["result"], {"summary": "ok"})

    def test_sqlite_job_failure_records_error(self):
        jid = self.store.create_job("alice", "index")
        self.store.update_job(jid, "failed", error="Subtitles disabled")
        job = self.store.get_job(jid, "alice")
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["error"], "Subtitles disabled")

    def test_auth_token_guest_mode_issues_guest_prefix(self):
        with (
            patch.object(api, "CHECKPOINT_DB", self.cp_db),
            patch.object(api, "app_store", self.store),
            patch.object(api, "API_ACCESS_KEY", None),
        ):
            with TestClient(api.app) as client:
                resp = client.post("/auth/token")
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertTrue(body["user_id"].startswith("guest_"))
                self.assertEqual(body["token_type"], "bearer")

    def test_direct_x_api_key_header_authenticates_when_configured(self):
        fake_store = MagicMock()
        fake_store.get.return_value = {"metadatas": [{"video_id": "v1"}]}
        with (
            patch.object(api, "CHECKPOINT_DB", self.cp_db),
            patch.object(api, "app_store", self.store),
            patch.object(api, "API_ACCESS_KEY", "master-key"),
            patch.object(api, "get_vector_store", return_value=fake_store),
        ):
            with TestClient(api.app) as client:
                ok = client.get("/videos", headers={"X-API-Key": "master-key"})
                bad = client.get("/videos", headers={"X-API-Key": "wrong-key"})
                self.assertEqual(ok.status_code, 200)
                self.assertEqual(bad.status_code, 401)

    def test_videos_index_sync_returns_snippets_count(self):
        with (
            patch.object(api, "CHECKPOINT_DB", self.cp_db),
            patch.object(api, "app_store", self.store),
            patch.object(api, "API_ACCESS_KEY", None),
            patch.object(api, "get_transcript", return_value=[{"text": "a", "start": 0.0, "duration": 1.0}]),
            patch.object(api, "create_vector_store"),
        ):
            with TestClient(api.app) as client:
                tok = client.post("/auth/token").json()["access_token"]
                resp = client.post(
                    "/videos/index",
                    headers={"Authorization": f"Bearer {tok}"},
                    json={"url": "https://youtu.be/uMzUB89uSxU", "replace_existing": True},
                )
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json(), {"video_id": "uMzUB89uSxU", "snippets": 1})

    def test_videos_index_background_handles_failure_cleanly(self):
        with (
            patch.object(api, "CHECKPOINT_DB", self.cp_db),
            patch.object(api, "app_store", self.store),
            patch.object(api, "API_ACCESS_KEY", None),
            patch.object(api, "get_transcript", side_effect=ValueError("Subtitles disabled")),
        ):
            with TestClient(api.app) as client:
                tok = client.post("/auth/token").json()["access_token"]
                hdrs = {"Authorization": f"Bearer {tok}"}
                resp = client.post(
                    "/videos/index",
                    headers=hdrs,
                    json={"url": "https://youtu.be/uMzUB89uSxU", "background": True},
                )
                self.assertEqual(resp.status_code, 202)
                jid = resp.json()["job_id"]
                for _ in range(40):
                    jr = client.get(f"/jobs/{jid}", headers=hdrs).json()
                    if jr["status"] == "failed":
                        break
                    time.sleep(0.05)
                self.assertEqual(jr["status"], "failed")
                self.assertIn("Subtitles disabled", jr["error"])

    def test_videos_summarize_accepts_url_or_video_id_and_rejects_missing_both(self):
        with (
            patch.object(api, "CHECKPOINT_DB", self.cp_db),
            patch.object(api, "app_store", self.store),
            patch.object(api, "API_ACCESS_KEY", None),
            patch.object(api, "get_vector_store", return_value=MagicMock()),
            patch.object(api, "load_transcript_for_video", return_value=[{"text": "hi", "start": 0.0, "duration": 1.0}]),
            patch.object(api, "summarize_transcript", return_value="Summary"),
        ):
            with TestClient(api.app) as client:
                tok = client.post("/auth/token").json()["access_token"]
                hdrs = {"Authorization": f"Bearer {tok}"}
                by_url = client.post("/videos/summarize", headers=hdrs, json={"url": "https://youtu.be/uMzUB89uSxU"})
                by_id = client.post("/videos/summarize", headers=hdrs, json={"video_id": "uMzUB89uSxU", "language": "Hindi"})
                missing = client.post("/videos/summarize", headers=hdrs, json={})
                self.assertEqual(by_url.status_code, 200)
                self.assertEqual(by_url.json()["video_id"], "uMzUB89uSxU")
                self.assertEqual(by_id.status_code, 200)
                self.assertEqual(by_id.json()["language"], "Hindi")
                self.assertEqual(missing.status_code, 400)

    def test_chat_whitespace_question_returns_400(self):
        with (
            patch.object(api, "CHECKPOINT_DB", self.cp_db),
            patch.object(api, "app_store", self.store),
            patch.object(api, "API_ACCESS_KEY", None),
        ):
            with TestClient(api.app) as client:
                tok = client.post("/auth/token").json()["access_token"]
                resp = client.post("/chat", headers={"Authorization": f"Bearer {tok}"}, json={"question": "   "})
                self.assertEqual(resp.status_code, 400)

    def test_chat_sse_emits_error_event_on_workflow_exception(self):
        with (
            patch.object(api, "CHECKPOINT_DB", self.cp_db),
            patch.object(api, "app_store", self.store),
            patch.object(api, "API_ACCESS_KEY", None),
            patch.object(workflow, "create_question_rewriter", side_effect=RuntimeError("boom")),
        ):
            with TestClient(api.app) as client:
                tok = client.post("/auth/token").json()["access_token"]
                resp = client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {tok}"},
                    json={"question": "What is AI?", "stream": True},
                )
                self.assertEqual(resp.status_code, 200)
                self.assertIn("event: error", resp.text)

    def test_chat_non_stream_returns_500_on_workflow_exception(self):
        with (
            patch.object(api, "CHECKPOINT_DB", self.cp_db),
            patch.object(api, "app_store", self.store),
            patch.object(api, "API_ACCESS_KEY", None),
            patch.object(workflow, "create_question_rewriter", side_effect=RuntimeError("boom")),
        ):
            with TestClient(api.app) as client:
                tok = client.post("/auth/token").json()["access_token"]
                resp = client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {tok}"},
                    json={"question": "What is AI?", "stream": False},
                )
                self.assertEqual(resp.status_code, 500)

    def test_job_polling_uses_higher_poll_budget_than_llm_budget(self):
        jid = self.store.create_job("poll_user", "summarize")
        self.store.update_job(jid, "completed", result={"summary": "done"})
        with (
            patch.object(api, "CHECKPOINT_DB", self.cp_db),
            patch.object(api, "app_store", self.store),
            patch.object(api, "API_ACCESS_KEY", None),
            patch.object(api, "RATE_LIMIT_PER_MINUTE", 1),
        ):
            with TestClient(api.app) as client:
                tok = api.create_access_token("poll_user")
                hdrs = {"Authorization": f"Bearer {tok}"}
                for _ in range(10):
                    self.assertEqual(client.get(f"/jobs/{jid}", headers=hdrs).status_code, 200)


# Protected route enforcement matrix (every protected endpoint must return 401 without auth)
for _r_idx, (_method, _path, _body) in enumerate([
    ("GET", "/videos", None),
    ("POST", "/videos/index", {"url": "https://youtu.be/uMzUB89uSxU"}),
    ("POST", "/videos/summarize", {"video_id": "uMzUB89uSxU"}),
    ("GET", "/jobs/abc-123", None),
    ("POST", "/chat/new", None),
    ("GET", "/chat/abc-123", None),
    ("POST", "/chat", {"question": "hi"}),
]):
    def _make_unauth_test(method=_method, path=_path, body=_body):
        def _test(self):
            with (
                patch.object(api, "CHECKPOINT_DB", self.cp_db),
                patch.object(api, "app_store", self.store),
            ):
                with TestClient(api.app) as client:
                    r = client.request(method, path, json=body)
                    self.assertEqual(r.status_code, 401)
        return _test
    setattr(TestApiFeature, f"test_unauthenticated_rejected_{_r_idx}", _make_unauth_test())

# Malformed bearer token variants
for _tok_idx, _bad_header in enumerate([
    "",
    "Bearer",
    "Bearer ",
    "Basic abc123",
    "Bearer not_a_dot_token",
    "Bearer invalid_b64.invalid_sig",
    "Bearer eyJzdWIiOiJ1In0.bad_sig",
    "Bearer @@@.@@@",
]):
    def _make_bad_token_test(bad_header=_bad_header):
        def _test(self):
            with (
                patch.object(api, "CHECKPOINT_DB", self.cp_db),
                patch.object(api, "app_store", self.store),
            ):
                with TestClient(api.app) as client:
                    r = client.get("/videos", headers={"Authorization": bad_header})
                    self.assertEqual(r.status_code, 401)
        return _test
    setattr(TestApiFeature, f"test_malformed_auth_header_{_tok_idx}", _make_bad_token_test())

# Exception mapping on /videos/index and /videos/summarize
for _exc_idx, (_exc, _expected_status) in enumerate([
    (ValueError("Invalid URL"), 400),
    (TranscriptsDisabled("v1"), 400),
    (VideoUnavailable("v1"), 400),
    (NoTranscriptFound("v1", ["en"], {}), 400),
    (RuntimeError("unexpected crash"), 500),
]):
    def _make_err_map_test(exc=_exc, status=_expected_status):
        def _test(self):
            with (
                patch.object(api, "CHECKPOINT_DB", self.cp_db),
                patch.object(api, "app_store", self.store),
                patch.object(api, "API_ACCESS_KEY", None),
                patch.object(api, "get_transcript", side_effect=exc),
            ):
                with TestClient(api.app) as client:
                    tok = client.post("/auth/token").json()["access_token"]
                    r = client.post(
                        "/videos/index",
                        headers={"Authorization": f"Bearer {tok}"},
                        json={"url": "https://youtu.be/uMzUB89uSxU"},
                    )
                    self.assertEqual(r.status_code, status)
        return _test
    setattr(TestApiFeature, f"test_index_error_mapping_{_exc_idx}", _make_err_map_test())

# Validation 422 cases for request schemas
for _val_idx, (_endpoint, _payload) in enumerate([
    ("/videos/index", {}),
    ("/videos/index", {"url": ""}),
    ("/chat", {}),
    ("/chat", {"question": ""}),
]):
    def _make_422_test(endpoint=_endpoint, payload=_payload):
        def _test(self):
            with (
                patch.object(api, "CHECKPOINT_DB", self.cp_db),
                patch.object(api, "app_store", self.store),
                patch.object(api, "API_ACCESS_KEY", None),
            ):
                with TestClient(api.app) as client:
                    tok = client.post("/auth/token").json()["access_token"]
                    r = client.post(endpoint, headers={"Authorization": f"Bearer {tok}"}, json=payload)
                    self.assertEqual(r.status_code, 422)
        return _test
    setattr(TestApiFeature, f"test_schema_validation_422_{_val_idx}", _make_422_test())

# Unique user token isolation sweep across 12 distinct user IDs
for _u_idx in range(12):
    def _make_token_user_test(uid=f"user_matrix_{_u_idx}"):
        def _test(self):
            t = api.create_access_token(uid)
            self.assertEqual(api.verify_access_token(t), uid)
        return _test
    setattr(TestApiFeature, f"test_token_roundtrip_user_{_u_idx}", _make_token_user_test())
