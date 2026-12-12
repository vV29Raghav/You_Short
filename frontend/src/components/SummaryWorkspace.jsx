import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Check,
  Copy,
  Download,
  FileText,
  Loader2,
  MessageSquare,
  Sparkles,
} from "lucide-react";

const LANGUAGES = ["English", "Hindi", "Spanish", "French", "German", "Japanese"];

export default function SummaryWorkspace({
  videos,
  videoMeta,
  selectedVideoId,
  summaries,
  onGenerateSummary,
  onAskAboutVideo,
}) {
  const [targetVideoId, setTargetVideoId] = useState(selectedVideoId || videos[0] || "");
  const [language, setLanguage] = useState("English");
  const [customLanguage, setCustomLanguage] = useState("");
  const [loading, setLoading] = useState(false);
  const [jobStatus, setJobStatus] = useState("");
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (selectedVideoId) {
      setTargetVideoId(selectedVideoId);
    } else if (!targetVideoId && videos.length > 0) {
      setTargetVideoId(videos[0]);
    }
  }, [selectedVideoId, videos, targetVideoId]);

  const activeLang = language === "Other" ? customLanguage.trim() || "English" : language;
  const cacheKey = `${targetVideoId}:${activeLang}`;
  const currentSummary = summaries[cacheKey] || "";

  async function handleGenerate(event) {
    event.preventDefault();
    if (!targetVideoId || loading) {
      return;
    }
    setError("");
    setLoading(true);
    setJobStatus("queued");

    try {
      await onGenerateSummary(targetVideoId, activeLang, {
        onStatus: (status) => setJobStatus(status),
      });
      setJobStatus("");
    } catch (err) {
      setError(err.message || "Failed to generate summary.");
      setJobStatus("");
    } finally {
      setLoading(false);
    }
  }

  async function handleCopy() {
    if (!currentSummary) {
      return;
    }
    try {
      await navigator.clipboard.writeText(currentSummary);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard permission failures.
    }
  }

  function handleDownload() {
    if (!currentSummary) {
      return;
    }
    const blob = new Blob([currentSummary], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${targetVideoId}-summary-${activeLang.toLowerCase()}.md`;
    link.click();
    URL.revokeObjectURL(url);
  }

  if (videos.length === 0) {
    return (
      <div className="empty-chat">
        <div className="empty-chat-badge">
          <FileText size={22} />
        </div>
        <h2>No videos ready to summarize</h2>
        <p>Index a YouTube video from the sidebar first, then generate structured notes here.</p>
      </div>
    );
  }

  return (
    <div className="summary-workspace">
      <form className="summary-controls" onSubmit={handleGenerate}>
        <div className="control-group">
          <label htmlFor="summary-video-select">Video</label>
          <select
            id="summary-video-select"
            value={targetVideoId}
            onChange={(e) => setTargetVideoId(e.target.value)}
            disabled={loading}
          >
            {videos.map((vid) => (
              <option key={vid} value={vid}>
                {videoMeta[vid]?.title ? `${videoMeta[vid].title} (${vid})` : vid}
              </option>
            ))}
          </select>
        </div>

        <div className="control-group">
          <label htmlFor="summary-lang-select">Language</label>
          <select
            id="summary-lang-select"
            value={language}
            onChange={(e) => setLanguage(e.target.value)}
            disabled={loading}
          >
            {LANGUAGES.map((lang) => (
              <option key={lang} value={lang}>
                {lang}
              </option>
            ))}
            <option value="Other">Custom...</option>
          </select>
        </div>

        {language === "Other" && (
          <div className="control-group">
            <label htmlFor="custom-lang-input">Custom Language</label>
            <input
              id="custom-lang-input"
              type="text"
              placeholder="e.g., Telugu"
              value={customLanguage}
              onChange={(e) => setCustomLanguage(e.target.value)}
              disabled={loading}
            />
          </div>
        )}

        <button type="submit" className="btn-primary summary-submit" disabled={loading || !targetVideoId}>
          {loading ? <Loader2 size={16} className="spin" /> : <Sparkles size={16} />}
          <span>{loading ? "Summarizing..." : "Generate Summary"}</span>
        </button>
      </form>

      {loading && (
        <div className="summary-progress">
          <Loader2 size={18} className="spin" />
          <span>
            {jobStatus === "queued"
              ? "Job queued — starting Map-Reduce pipeline..."
              : "Summarizing transcript sections and synthesizing final notes..."}
          </span>
        </div>
      )}

      {error && <div className="error-banner">{error}</div>}

      {currentSummary ? (
        <div className="summary-card">
          <div className="summary-card-header">
            <div>
              <h3>{videoMeta[targetVideoId]?.title || targetVideoId}</h3>
              <span className="summary-meta">Language: {activeLang}</span>
            </div>
            <div className="summary-actions">
              <button type="button" className="btn-ghost btn-sm" onClick={handleCopy}>
                {copied ? <Check size={14} /> : <Copy size={14} />}
                {copied ? "Copied" : "Copy"}
              </button>
              <button type="button" className="btn-ghost btn-sm" onClick={handleDownload}>
                <Download size={14} /> Download .md
              </button>
              <button
                type="button"
                className="btn-primary btn-sm"
                onClick={() => onAskAboutVideo(targetVideoId)}
              >
                <MessageSquare size={14} /> Ask Q&amp;A
              </button>
            </div>
          </div>
          <div className="markdown-body summary-body">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{currentSummary}</ReactMarkdown>
          </div>
        </div>
      ) : (
        !loading && (
          <div className="empty-summary-hint">
            <FileText size={28} />
            <p>
              Select a video and language above to generate a 6-part structured study summary
              (main topic, detailed explanation, takeaways, terms, examples, conclusion).
            </p>
          </div>
        )
      )}
    </div>
  );
}
