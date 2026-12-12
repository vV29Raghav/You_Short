import { useCallback, useEffect, useRef, useState } from "react";
import { FileText, Menu, MessageSquare, Play, X } from "lucide-react";

import {
  AuthRequiredError,
  checkHealth,
  createNewThread,
  ensureAuth,
  fetchChatHistory,
  fetchVideoMeta,
  fetchVideos,
  getStoredThreadId,
  indexVideo,
  requestToken,
  setStoredThreadId,
  streamChat,
  summarizeVideo,
} from "./apiClient";
import AuthModal from "./components/AuthModal";
import ChatWorkspace from "./components/ChatWorkspace";
import SummaryWorkspace from "./components/SummaryWorkspace";
import VideoPlayerModal from "./components/VideoPlayerModal";
import VideoSidebar from "./components/VideoSidebar";

export default function App() {
  const [backendOnline, setBackendOnline] = useState(false);
  const [authOpen, setAuthOpen] = useState(false);
  const [authError, setAuthError] = useState("");
  const [videos, setVideos] = useState([]);
  const [videoMeta, setVideoMeta] = useState({});
  const [selectedVideoId, setSelectedVideoId] = useState(null);
  const [activeTab, setActiveTab] = useState("chat");
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [threadId, setThreadId] = useState(() => getStoredThreadId());
  const [messages, setMessages] = useState([]);
  const [streaming, setStreaming] = useState(false);
  const [summaries, setSummaries] = useState({});
  const [playerState, setPlayerState] = useState({ videoId: null, startTime: 0 });
  const [toast, setToast] = useState("");

  const abortRef = useRef(null);

  const showToast = useCallback((message) => {
    setToast(message);
    setTimeout(() => setToast(""), 4200);
  }, []);

  const hydrateVideoMetadata = useCallback(async (ids) => {
    const entries = await Promise.all(ids.map(async (id) => [id, await fetchVideoMeta(id)]));
    setVideoMeta((prev) => ({ ...prev, ...Object.fromEntries(entries) }));
  }, []);

  const loadWorkspaceData = useCallback(async () => {
    await ensureAuth();
    const list = await fetchVideos();
    setVideos(list);
    if (list.length > 0) {
      hydrateVideoMetadata(list);
    }

    const savedThread = getStoredThreadId();
    if (savedThread) {
      try {
        const history = await fetchChatHistory(savedThread);
        setThreadId(savedThread);
        setMessages(
          history.map((msg, i) => ({
            id: `hist-${i}-${Date.now()}`,
            role: msg.role === "human" ? "human" : "ai",
            content: msg.content,
            sources: [],
          }))
        );
      } catch {
        // Ignore stale thread errors and start clean on next message.
      }
    }
  }, [hydrateVideoMetadata]);

  useEffect(() => {
    let active = true;

    async function bootstrap() {
      try {
        await checkHealth();
        if (active) {
          setBackendOnline(true);
        }
        await loadWorkspaceData();
      } catch (err) {
        if (!active) {
          return;
        }
        if (err instanceof AuthRequiredError) {
          setAuthOpen(true);
        } else {
          setBackendOnline(false);
          showToast(err.message || "Could not reach backend API.");
        }
      }
    }

    bootstrap();
    return () => {
      active = false;
    };
  }, [loadWorkspaceData, showToast]);

  async function handleAuthSubmit(apiKey) {
    setAuthError("");
    try {
      await requestToken(apiKey);
      setAuthOpen(false);
      await loadWorkspaceData();
    } catch (err) {
      setAuthError(err.message || "Invalid API access key.");
    }
  }

  async function handleIndexVideo(url, options) {
    try {
      const result = await indexVideo(url, options);
      const updated = await fetchVideos();
      setVideos(updated);
      hydrateVideoMetadata(updated);
      showToast(`Video ${result.video_id} indexed and ready!`);
      return result;
    } catch (err) {
      if (err instanceof AuthRequiredError) {
        setAuthOpen(true);
      }
      throw err;
    }
  }

  async function handleNewChat() {
    try {
      const newId = await createNewThread();
      setThreadId(newId);
      setMessages([]);
      showToast("Started a new conversation.");
    } catch (err) {
      if (err instanceof AuthRequiredError) {
        setAuthOpen(true);
      } else {
        showToast(err.message || "Could not start a new chat.");
      }
    }
  }

  async function handleSendMessage(question) {
    const userMsgId = `u-${Date.now()}`;
    const aiMsgId = `a-${Date.now() + 1}`;
    let activeThread = threadId;

    setMessages((prev) => [
      ...prev,
      { id: userMsgId, role: "human", content: question },
      { id: aiMsgId, role: "ai", content: "", sources: [] },
    ]);
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      if (!activeThread) {
        activeThread = await createNewThread();
        setThreadId(activeThread);
      }

      await streamChat({
        question,
        videoId: selectedVideoId,
        threadId: activeThread,
        signal: controller.signal,
        onToken: (token) => {
          setMessages((prev) =>
            prev.map((m) => (m.id === aiMsgId ? { ...m, content: m.content + token } : m))
          );
        },
        onAnswer: (fullText) => {
          setMessages((prev) =>
            prev.map((m) => (m.id === aiMsgId ? { ...m, content: fullText } : m))
          );
        },
        onSources: (sources) => {
          setMessages((prev) =>
            prev.map((m) => (m.id === aiMsgId ? { ...m, sources } : m))
          );
        },
        onDone: (payload) => {
          if (payload.thread_id) {
            setThreadId(payload.thread_id);
            setStoredThreadId(payload.thread_id);
          }
        },
        onError: (err) => {
          showToast(err.message);
        },
      });
    } catch (err) {
      if (err.name === "AbortError") {
        showToast("Generation stopped.");
      } else if (err instanceof AuthRequiredError) {
        setAuthOpen(true);
      } else {
        showToast(err.message || "Failed to get answer.");
        setMessages((prev) =>
          prev.map((m) =>
            m.id === aiMsgId && !m.content
              ? { ...m, content: "Sorry, something went wrong. Please try again." }
              : m
          )
        );
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  }

  function handleStopStreaming() {
    abortRef.current?.abort();
  }

  async function handleGenerateSummary(videoId, language, options) {
    try {
      const result = await summarizeVideo(videoId, language, options);
      const key = `${videoId}:${language}`;
      setSummaries((prev) => ({ ...prev, [key]: result.summary }));
      return result;
    } catch (err) {
      if (err instanceof AuthRequiredError) {
        setAuthOpen(true);
      }
      throw err;
    }
  }

  function handleOpenPlayer(videoId, startTime = 0) {
    setPlayerState({ videoId, startTime });
  }

  return (
    <div className="app-shell">
      <VideoSidebar
        videos={videos}
        videoMeta={videoMeta}
        selectedVideoId={selectedVideoId}
        onSelectVideo={setSelectedVideoId}
        onIndexVideo={handleIndexVideo}
        onOpenPlayer={handleOpenPlayer}
        onQuickSummarize={(vid) => {
          setSelectedVideoId(vid);
          setActiveTab("summary");
        }}
        backendOnline={backendOnline}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn mobile-only"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open video library"
            >
              <Menu size={18} />
            </button>
            <div className="tabs">
              <button
                type="button"
                className={`tab-btn ${activeTab === "chat" ? "active" : ""}`}
                onClick={() => setActiveTab("chat")}
              >
                <MessageSquare size={15} />
                <span>Interactive Q&amp;A</span>
              </button>
              <button
                type="button"
                className={`tab-btn ${activeTab === "summary" ? "active" : ""}`}
                onClick={() => setActiveTab("summary")}
              >
                <FileText size={15} />
                <span>Summary Studio</span>
              </button>
            </div>
          </div>

          {selectedVideoId && !playerState.videoId && (
            <button
              type="button"
              className="btn-ghost btn-sm"
              onClick={() => handleOpenPlayer(selectedVideoId, 0)}
            >
              <Play size={14} /> Preview Video
            </button>
          )}
        </header>

        {playerState.videoId && (
          <VideoPlayerModal
            videoId={playerState.videoId}
            startTime={playerState.startTime}
            title={videoMeta[playerState.videoId]?.title}
            onClose={() => setPlayerState({ videoId: null, startTime: 0 })}
          />
        )}

        <section className="workspace-container">
          {activeTab === "chat" ? (
            <ChatWorkspace
              messages={messages}
              streaming={streaming}
              selectedVideoId={selectedVideoId}
              videoMeta={videoMeta}
              onSendMessage={handleSendMessage}
              onStopStreaming={handleStopStreaming}
              onNewChat={handleNewChat}
              onJumpToTimestamp={handleOpenPlayer}
              hasVideos={videos.length > 0}
            />
          ) : (
            <SummaryWorkspace
              videos={videos}
              videoMeta={videoMeta}
              selectedVideoId={selectedVideoId}
              summaries={summaries}
              onGenerateSummary={handleGenerateSummary}
              onAskAboutVideo={(vid) => {
                setSelectedVideoId(vid);
                setActiveTab("chat");
              }}
            />
          )}
        </section>
      </main>

      {toast && (
        <div className="toast" role="status">
          <span>{toast}</span>
          <button type="button" className="icon-btn" onClick={() => setToast("")}>
            <X size={14} />
          </button>
        </div>
      )}

      <AuthModal open={authOpen} onSubmit={handleAuthSubmit} error={authError} />
    </div>
  );
}
