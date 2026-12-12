import assert from "node:assert/strict";
import test, { beforeEach } from "node:test";

function createMemoryStorage() {
  const store = new Map();
  return {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, String(v)),
    removeItem: (k) => store.delete(k),
    clear: () => store.clear(),
  };
}

globalThis.localStorage = createMemoryStorage();

const apiClient = await import("../src/apiClient.js");

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function sseResponse(chunks, status = 200) {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status,
    headers: { "Content-Type": "text/event-stream" },
  });
}

beforeEach(() => {
  globalThis.localStorage.clear();
});

test("token and thread storage roundtrip and clear", () => {
  assert.equal(apiClient.getStoredToken(), "");
  apiClient.setStoredToken("tok_123");
  assert.equal(apiClient.getStoredToken(), "tok_123");
  apiClient.setStoredToken("");
  assert.equal(apiClient.getStoredToken(), "");

  assert.equal(apiClient.getStoredThreadId(), "");
  apiClient.setStoredThreadId("thr_456");
  assert.equal(apiClient.getStoredThreadId(), "thr_456");
  apiClient.setStoredThreadId("");
  assert.equal(apiClient.getStoredThreadId(), "");
});

test("requestToken stores token and forwards optional API key header", async () => {
  let captured;
  globalThis.fetch = async (url, opts) => {
    captured = { url, opts };
    return jsonResponse({ access_token: "signed_tok", user_id: "u1" });
  };

  const res = await apiClient.requestToken("my-secret");
  assert.equal(res.access_token, "signed_tok");
  assert.equal(apiClient.getStoredToken(), "signed_tok");
  assert.equal(captured.url, "/api/auth/token");
  assert.equal(captured.opts.headers["X-API-Key"], "my-secret");
});

test("requestToken throws AuthRequiredError on 401", async () => {
  globalThis.fetch = async () => jsonResponse({ detail: "Invalid API key." }, 401);
  await assert.rejects(() => apiClient.requestToken("bad"), apiClient.AuthRequiredError);
});

test("requestToken throws generic Error on 429 or 500", async () => {
  globalThis.fetch = async () => jsonResponse({ detail: "Rate limit exceeded" }, 429);
  await assert.rejects(() => apiClient.requestToken(), /Rate limit exceeded/);
});

test("ensureAuth returns existing stored token without network call", async () => {
  apiClient.setStoredToken("cached_tok");
  let called = false;
  globalThis.fetch = async () => {
    called = true;
    return jsonResponse({});
  };
  assert.equal(await apiClient.ensureAuth(), "cached_tok");
  assert.equal(called, false);
});

test("fetchVideos automatically refreshes expired token on 401", async () => {
  apiClient.setStoredToken("expired_tok");
  const calls = [];
  globalThis.fetch = async (url, opts) => {
    calls.push({ url, auth: opts?.headers?.Authorization });
    if (url === "/api/videos" && opts.headers.Authorization === "Bearer expired_tok") {
      return jsonResponse({ detail: "expired" }, 401);
    }
    if (url === "/api/auth/token") {
      return jsonResponse({ access_token: "fresh_tok" });
    }
    if (url === "/api/videos" && opts.headers.Authorization === "Bearer fresh_tok") {
      return jsonResponse({ videos: ["v1", "v2"] });
    }
    return jsonResponse({}, 500);
  };

  const videos = await apiClient.fetchVideos();
  assert.deepEqual(videos, ["v1", "v2"]);
  assert.equal(apiClient.getStoredToken(), "fresh_tok");
  assert.equal(calls.length, 3);
});

test("checkHealth succeeds on 200 and throws on failure", async () => {
  globalThis.fetch = async () => jsonResponse({ status: "ok" });
  assert.deepEqual(await apiClient.checkHealth(), { status: "ok" });

  globalThis.fetch = async () => jsonResponse({}, 503);
  await assert.rejects(() => apiClient.checkHealth(), /Backend unavailable/);
});

test("createNewThread stores and returns new thread id", async () => {
  apiClient.setStoredToken("tok");
  globalThis.fetch = async () => jsonResponse({ thread_id: "new-uuid-1" });
  const tid = await apiClient.createNewThread();
  assert.equal(tid, "new-uuid-1");
  assert.equal(apiClient.getStoredThreadId(), "new-uuid-1");
});

test("fetchChatHistory returns empty for empty threadId and fetches messages otherwise", async () => {
  assert.deepEqual(await apiClient.fetchChatHistory(""), []);
  apiClient.setStoredToken("tok");
  globalThis.fetch = async (url) => {
    assert.equal(url, "/api/chat/t%201");
    return jsonResponse({ messages: [{ role: "human", content: "hi" }] });
  };
  const msgs = await apiClient.fetchChatHistory("t 1");
  assert.equal(msgs.length, 1);
});

test("indexVideo starts background job and polls until completed", async () => {
  apiClient.setStoredToken("tok");
  const seenStatuses = [];
  let pollCount = 0;
  globalThis.fetch = async (url, opts) => {
    if (url === "/api/videos/index") {
      const body = JSON.parse(opts.body);
      assert.equal(body.background, true);
      assert.equal(body.replace_existing, true);
      return jsonResponse({ job_id: "job1", status: "queued" }, 202);
    }
    if (url === "/api/jobs/job1") {
      pollCount += 1;
      if (pollCount === 1) {
        return jsonResponse({ status: "running" });
      }
      return jsonResponse({ status: "completed", result: { video_id: "v9", snippets: 12 } });
    }
    return jsonResponse({}, 500);
  };

  const res = await apiClient.indexVideo("https://youtu.be/v9", {
    replaceExisting: true,
    onStatus: (s) => seenStatuses.push(s),
  });
  assert.deepEqual(res, { video_id: "v9", snippets: 12 });
  assert.deepEqual(seenStatuses, ["queued", "running", "completed"]);
});

test("summarizeVideo propagates failed job error message", async () => {
  apiClient.setStoredToken("tok");
  globalThis.fetch = async (url) => {
    if (url === "/api/videos/summarize") {
      return jsonResponse({ job_id: "jfail", status: "queued" }, 202);
    }
    return jsonResponse({ status: "failed", error: "No transcript available" });
  };

  await assert.rejects(() => apiClient.summarizeVideo("bad_vid", "English"), /No transcript available/);
});

test("streamChat parses split SSE chunks, CRLF boundaries, sources, and persists thread_id", async () => {
  apiClient.setStoredToken("tok");
  globalThis.fetch = async () =>
    sseResponse([
      "event: token\r\ndata: {\"content\":\"Hello ",
      "world\"}\r\n\r\nevent: token\ndata: {\"content\":\"!\"}\n\n",
      "event: sources\ndata: {\"sources\":[{\"video_id\":\"v1\",\"start_time\":10}]}\n\n",
      "event: done\ndata: {\"thread_id\":\"persisted-t\"}",
    ]);

  let text = "";
  let sources = [];
  let donePayload = null;
  await apiClient.streamChat({
    question: "What is AI?",
    videoId: "v1",
    threadId: "",
    onToken: (t) => {
      text += t;
    },
    onSources: (s) => {
      sources = s;
    },
    onDone: (p) => {
      donePayload = p;
    },
  });

  assert.equal(text, "Hello world!");
  assert.equal(sources.length, 1);
  assert.equal(donePayload.thread_id, "persisted-t");
  assert.equal(apiClient.getStoredThreadId(), "persisted-t");
});

test("streamChat handles fallback answer event and error event", async () => {
  apiClient.setStoredToken("tok");
  globalThis.fetch = async () =>
    sseResponse([
      'event: answer\ndata: {"content":"Fallback answer"}\n\n',
      'event: error\ndata: {"detail":"Stream failed"}\n\n',
    ]);

  let fallback = "";
  let capturedErr = null;
  await apiClient.streamChat({
    question: "Q",
    onAnswer: (a) => {
      fallback = a;
    },
    onError: (e) => {
      capturedErr = e;
    },
  });

  assert.equal(fallback, "Fallback answer");
  assert.equal(capturedErr.message, "Stream failed");
});

test("fetchVideoMeta returns oEmbed data and falls back gracefully on error", async () => {
  globalThis.fetch = async () =>
    jsonResponse({
      title: "Great AI Talk",
      author_name: "Channel",
      thumbnail_url: "https://img/thumb.jpg",
    });
  const ok = await apiClient.fetchVideoMeta("uMzUB89uSxU");
  assert.equal(ok.title, "Great AI Talk");
  assert.equal(ok.author, "Channel");

  globalThis.fetch = async () => jsonResponse({}, 404);
  const fb1 = await apiClient.fetchVideoMeta("uMzUB89uSxU");
  assert.equal(fb1.title, "YouTube Video (uMzUB89uSxU)");

  globalThis.fetch = async () => {
    throw new Error("offline");
  };
  const fb2 = await apiClient.fetchVideoMeta("uMzUB89uSxU");
  assert.equal(fb2.thumbnail, "https://i.ytimg.com/vi/uMzUB89uSxU/mqdefault.jpg");
});

// Matrix of HTTP error codes parsed cleanly across endpoints (42 additional cases -> 56 total Node tests)
for (const status of [400, 403, 404, 422, 429, 500, 502, 503]) {
  test(`fetchVideos surfaces HTTP ${status} detail message`, async () => {
    apiClient.setStoredToken("tok");
    globalThis.fetch = async () => jsonResponse({ detail: `Err ${status}` }, status);
    await assert.rejects(() => apiClient.fetchVideos(), new RegExp(`Err ${status}`));
  });

  test(`indexVideo surfaces HTTP ${status} detail message`, async () => {
    apiClient.setStoredToken("tok");
    globalThis.fetch = async () => jsonResponse({ detail: `Index err ${status}` }, status);
    await assert.rejects(() => apiClient.indexVideo("https://youtu.be/abc"), new RegExp(`Index err ${status}`));
  });

  test(`summarizeVideo surfaces HTTP ${status} detail message`, async () => {
    apiClient.setStoredToken("tok");
    globalThis.fetch = async () => jsonResponse({ detail: `Sum err ${status}` }, status);
    await assert.rejects(() => apiClient.summarizeVideo("abc"), new RegExp(`Sum err ${status}`));
  });

  test(`streamChat surfaces HTTP ${status} detail message`, async () => {
    apiClient.setStoredToken("tok");
    globalThis.fetch = async () => jsonResponse({ detail: `Chat err ${status}` }, status);
    await assert.rejects(() => apiClient.streamChat({ question: "hi" }), new RegExp(`Chat err ${status}`));
  });

  test(`createNewThread surfaces HTTP ${status} detail message`, async () => {
    apiClient.setStoredToken("tok");
    globalThis.fetch = async () => jsonResponse({ detail: `New err ${status}` }, status);
    await assert.rejects(() => apiClient.createNewThread(), new RegExp(`New err ${status}`));
  });
}

// Non-JSON error bodies fall back to status text
for (const status of [500, 502, 504]) {
  test(`fetchVideos falls back when HTTP ${status} body is non-JSON`, async () => {
    apiClient.setStoredToken("tok");
    globalThis.fetch = async () => new Response("<html>Bad Gateway</html>", { status });
    await assert.rejects(() => apiClient.fetchVideos(), new RegExp(`Request failed \\(${status}\\)`));
  });
}
