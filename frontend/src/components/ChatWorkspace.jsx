import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Bot,
  Check,
  Copy,
  ExternalLink,
  Play,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  User,
} from "lucide-react";

const STARTER_PROMPTS = [
  "What is the main topic of this video?",
  "Explain the key concepts with practical examples.",
  "What important technical terms are discussed?",
  "What are the main takeaways?",
];

function formatTimestamp(secondsValue) {
  const total = Math.max(0, Math.floor(secondsValue || 0));
  const mins = String(Math.floor(total / 60)).padStart(2, "0");
  const secs = String(total % 60).padStart(2, "0");
  return `${mins}:${secs}`;
}

export default function ChatWorkspace({
  messages,
  streaming,
  selectedVideoId,
  videoMeta,
  onSendMessage,
  onStopStreaming,
  onNewChat,
  onJumpToTimestamp,
  hasVideos,
}) {
  const [input, setInput] = useState("");
  const [copiedIdx, setCopiedIdx] = useState(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streaming]);

  function submitQuestion(text) {
    const trimmed = text.trim();
    if (!trimmed || streaming) {
      return;
    }
    setInput("");
    onSendMessage(trimmed);
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitQuestion(input);
    }
  }

  async function handleCopy(text, idx) {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedIdx(idx);
      setTimeout(() => setCopiedIdx(null), 1800);
    } catch {
      // Clipboard blocked in non-HTTPS contexts; ignore silently.
    }
  }

  const scopeTitle = selectedVideoId
    ? videoMeta[selectedVideoId]?.title || selectedVideoId
    : "All Indexed Videos";

  return (
    <div className="chat-workspace">
      <div className="workspace-bar">
        <div className="scope-pill">
          <span className="scope-pill-label">Scope:</span>
          <strong>{scopeTitle}</strong>
        </div>
        <button
          type="button"
          className="btn-ghost btn-sm"
          onClick={onNewChat}
          disabled={streaming}
          title="Start a fresh conversation thread"
        >
          <RotateCcw size={14} /> New Chat
        </button>
      </div>

      <div className="messages-scroll">
        {messages.length === 0 ? (
          <div className="empty-chat">
            <div className="empty-chat-badge">
              <Sparkles size={22} />
            </div>
            <h2>Ask anything about your videos</h2>
            <p>
              Answers stream live from Gemini grounded in retrieved transcript chunks,
              complete with clickable video timestamps.
            </p>
            {hasVideos ? (
              <div className="starter-grid">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="starter-chip"
                    onClick={() => submitQuestion(prompt)}
                    disabled={streaming}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            ) : (
              <p className="muted-hint">
                Index a YouTube URL in the left panel to unlock Q&amp;A.
              </p>
            )}
          </div>
        ) : (
          <div className="messages-list">
            {messages.map((msg, idx) => {
              const isUser = msg.role === "human";
              const isLastAssistant = !isUser && idx === messages.length - 1;
              return (
                <div key={msg.id || idx} className={`message-row ${isUser ? "user" : "assistant"}`}>
                  <div className={`avatar ${isUser ? "avatar-user" : "avatar-ai"}`}>
                    {isUser ? <User size={16} /> : <Bot size={16} />}
                  </div>
                  <div className="message-content-wrap">
                    <div className={`bubble ${isUser ? "bubble-user" : "bubble-ai"}`}>
                      {isUser ? (
                        <p>{msg.content}</p>
                      ) : (
                        <div className="markdown-body">
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>
                            {msg.content || (streaming && isLastAssistant ? "Thinking..." : "")}
                          </ReactMarkdown>
                          {streaming && isLastAssistant && <span className="typing-cursor" />}
                        </div>
                      )}
                    </div>

                    {!isUser && msg.content && !(streaming && isLastAssistant) && (
                      <div className="message-tools">
                        <button
                          type="button"
                          className="chip-btn"
                          onClick={() => handleCopy(msg.content, idx)}
                        >
                          {copiedIdx === idx ? <Check size={12} /> : <Copy size={12} />}
                          {copiedIdx === idx ? "Copied" : "Copy"}
                        </button>
                      </div>
                    )}

                    {!isUser && msg.sources && msg.sources.length > 0 && (
                      <div className="sources-block">
                        <div className="sources-heading">
                          Sources ({msg.sources.length})
                        </div>
                        <div className="sources-grid">
                          {msg.sources.map((src, sIdx) => {
                            const ts = formatTimestamp(src.start_time);
                            const vidTitle = videoMeta[src.video_id]?.title || src.video_id;
                            return (
                              <div key={`${src.video_id}-${sIdx}`} className="source-card">
                                <div className="source-top">
                                  <button
                                    type="button"
                                    className="timestamp-btn"
                                    onClick={() => onJumpToTimestamp(src.video_id, src.start_time)}
                                    title="Play this moment in the embedded player"
                                  >
                                    <Play size={11} /> {ts}
                                  </button>
                                  <span className="source-video-name" title={vidTitle}>
                                    {vidTitle}
                                  </span>
                                  <a
                                    href={src.url}
                                    target="_blank"
                                    rel="noreferrer"
                                    className="source-ext"
                                    title="Open on YouTube"
                                  >
                                    <ExternalLink size={12} />
                                  </a>
                                </div>
                                <p className="source-excerpt">{src.content}</p>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
            <div ref={bottomRef} />
          </div>
        )}
      </div>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          submitQuestion(input);
        }}
      >
        <textarea
          rows={1}
          placeholder={
            hasVideos
              ? `Ask about ${selectedVideoId ? "this video" : "all indexed videos"}... (Enter to send)`
              : "Index a video first to start asking questions..."
          }
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={!hasVideos || streaming}
        />
        {streaming ? (
          <button
            type="button"
            className="btn-stop"
            onClick={onStopStreaming}
            title="Stop generating"
          >
            <Square size={16} /> Stop
          </button>
        ) : (
          <button
            type="submit"
            className="btn-primary"
            disabled={!hasVideos || !input.trim()}
          >
            <Send size={16} /> Send
          </button>
        )}
      </form>
    </div>
  );
}
