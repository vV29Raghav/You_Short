const API_BASE = (import.meta.env?.VITE_API_BASE_URL || "/api").replace(/\/$/, "");
const TOKEN_KEY = "you_short_access_token";
const THREAD_KEY = "you_short_thread_id";

export class AuthRequiredError extends Error {
  constructor(message = "API access key required") {
    super(message);
    this.name = "AuthRequiredError";
  }
}

export function getStoredToken() {
  return localStorage.getItem(TOKEN_KEY) || "";
}

export function setStoredToken(token) {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

export function getStoredThreadId() {
  return localStorage.getItem(THREAD_KEY) || "";
}

export function setStoredThreadId(threadId) {
  if (threadId) {
    localStorage.setItem(THREAD_KEY, threadId);
  } else {
    localStorage.removeItem(THREAD_KEY);
  }
}

async function parseErrorMessage(response) {
  try {
    const data = await response.json();
    return data.detail || data.error || `Request failed (${response.status})`;
  } catch {
    return `Request failed (${response.status})`;
  }
}

export async function requestToken(apiKey = "") {
  const headers = { "Content-Type": "application/json" };
  if (apiKey) {
    headers["X-API-Key"] = apiKey;
  }
  const response = await fetch(`${API_BASE}/auth/token`, {
    method: "POST",
    headers,
    body: JSON.stringify(apiKey ? { api_key: apiKey } : {}),
  });
  if (response.status === 401) {
    throw new AuthRequiredError(await parseErrorMessage(response));
  }
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const data = await response.json();
  setStoredToken(data.access_token);
  return data;
}

export async function ensureAuth() {
  const existing = getStoredToken();
  if (existing) {
    return existing;
  }
  const data = await requestToken();
  return data.access_token;
}

async function authFetch(path, options = {}, retryOn401 = true) {
  const token = await ensureAuth();
  const headers = {
    ...(options.headers || {}),
    Authorization: `Bearer ${token}`,
  };

  const response = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (response.status === 401 && retryOn401) {
    setStoredToken("");
    const freshToken = await ensureAuth();
    return fetch(`${API_BASE}${path}`, {
      ...options,
      headers: {
        ...(options.headers || {}),
        Authorization: `Bearer ${freshToken}`,
      },
    });
  }
  return response;
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE}/health`);
  if (!response.ok) {
    throw new Error("Backend unavailable");
  }
  return response.json();
}

export async function fetchVideos() {
  const response = await authFetch("/videos");
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const data = await response.json();
  return data.videos || [];
}

export async function pollJob(jobId, onStatus) {
  for (let attempt = 0; attempt < 240; attempt += 1) {
    const response = await authFetch(`/jobs/${jobId}`);
    if (!response.ok) {
      throw new Error(await parseErrorMessage(response));
    }
    const job = await response.json();
    if (onStatus) {
      onStatus(job.status);
    }
    if (job.status === "completed") {
      return job.result;
    }
    if (job.status === "failed") {
      throw new Error(job.error || "Background task failed.");
    }
    await new Promise((resolve) => setTimeout(resolve, 900));
  }
  throw new Error("Task timed out. Please try again.");
}

export async function indexVideo(url, { replaceExisting = false, onStatus } = {}) {
  const response = await authFetch("/videos/index", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url,
      replace_existing: replaceExisting,
      background: true,
    }),
  });
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const job = await response.json();
  if (onStatus) {
    onStatus(job.status);
  }
  return pollJob(job.job_id, onStatus);
}

export async function summarizeVideo(videoId, language = "English", { onStatus } = {}) {
  const response = await authFetch("/videos/summarize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      video_id: videoId,
      language,
      background: true,
    }),
  });
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const job = await response.json();
  if (onStatus) {
    onStatus(job.status);
  }
  return pollJob(job.job_id, onStatus);
}

export async function createNewThread() {
  const response = await authFetch("/chat/new", { method: "POST" });
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const data = await response.json();
  setStoredThreadId(data.thread_id);
  return data.thread_id;
}

export async function fetchChatHistory(threadId) {
  if (!threadId) {
    return [];
  }
  const response = await authFetch(`/chat/${encodeURIComponent(threadId)}`);
  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  const data = await response.json();
  return data.messages || [];
}

export async function streamChat({
  question,
  videoId,
  threadId,
  signal,
  onToken,
  onAnswer,
  onSources,
  onDone,
  onError,
}) {
  const response = await authFetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({
      question,
      video_id: videoId || null,
      thread_id: threadId || null,
      stream: true,
    }),
  });

  if (!response.ok) {
    throw new Error(await parseErrorMessage(response));
  }
  if (!response.body) {
    throw new Error("Streaming not supported by browser.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatchBlock = (block) => {
    const lines = block.split(/\r?\n/);
    let eventName = "message";
    const dataLines = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (!dataLines.length) {
      return;
    }

    const payload = JSON.parse(dataLines.join("\n"));
    if (eventName === "token" && onToken) {
      onToken(payload.content || "");
    } else if (eventName === "answer" && onAnswer) {
      onAnswer(payload.content || "");
    } else if (eventName === "sources" && onSources) {
      onSources(payload.sources || []);
    } else if (eventName === "done") {
      if (payload.thread_id) {
        setStoredThreadId(payload.thread_id);
      }
      if (onDone) {
        onDone(payload);
      }
    } else if (eventName === "error") {
      const errMsg = payload.detail || "Failed to generate answer.";
      if (onError) {
        onError(new Error(errMsg));
      }
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || "";
    for (const block of parts) {
      if (block.trim()) {
        dispatchBlock(block);
      }
    }
  }

  if (buffer.trim()) {
    dispatchBlock(buffer);
  }
}

export async function fetchVideoMeta(videoId) {
  const fallback = {
    videoId,
    title: `YouTube Video (${videoId})`,
    author: "",
    thumbnail: `https://i.ytimg.com/vi/${videoId}/mqdefault.jpg`,
  };

  try {
    const url = `https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}&format=json`;
    const response = await fetch(url);
    if (!response.ok) {
      return fallback;
    }
    const data = await response.json();
    return {
      videoId,
      title: data.title || fallback.title,
      author: data.author_name || "",
      thumbnail: data.thumbnail_url || fallback.thumbnail,
    };
  } catch {
    return fallback;
  }
}
