import { useState } from "react";
import {
  CheckCircle2,
  Film,
  Layers,
  Loader2,
  Plus,
  Play,
  Sparkles,
  X,
} from "lucide-react";

const STATUS_LABELS = {
  queued: "Queued for processing...",
  running: "Extracting transcript & embedding chunks...",
  completed: "Video indexed!",
};

export default function VideoSidebar({
  videos,
  videoMeta,
  selectedVideoId,
  onSelectVideo,
  onIndexVideo,
  onOpenPlayer,
  onQuickSummarize,
  backendOnline,
  isOpen,
  onClose,
}) {
  const [url, setUrl] = useState("");
  const [replaceExisting, setReplaceExisting] = useState(false);
  const [indexing, setIndexing] = useState(false);
  const [jobStatus, setJobStatus] = useState("");
  const [error, setError] = useState("");

  async function handleSubmit(event) {
    event.preventDefault();
    const trimmed = url.trim();
    if (!trimmed || indexing) {
      return;
    }

    setError("");
    setIndexing(true);
    setJobStatus("queued");

    try {
      const result = await onIndexVideo(trimmed, {
        replaceExisting,
        onStatus: (status) => setJobStatus(status),
      });
      setUrl("");
      setReplaceExisting(false);
      if (result?.video_id) {
        onSelectVideo(result.video_id);
      }
      setTimeout(() => setJobStatus(""), 2500);
    } catch (err) {
      setError(err.message || "Could not index this video.");
      setJobStatus("");
    } finally {
      setIndexing(false);
    }
  }

  return (
    <>
      {isOpen && <div className="sidebar-backdrop" onClick={onClose} />}
      <aside className={`sidebar ${isOpen ? "sidebar-open" : ""}`}>
        <div className="sidebar-header">
          <div className="brand">
            <div className="brand-icon">
              <Sparkles size={18} />
            </div>
            <div>
              <h1>You_Short</h1>
              <div className="status-row">
                <span className={`status-dot ${backendOnline ? "online" : "offline"}`} />
                <span>{backendOnline ? "API Connected" : "Reconnecting..."}</span>
              </div>
            </div>
          </div>
          <button className="icon-btn mobile-only" onClick={onClose} aria-label="Close sidebar">
            <X size={18} />
          </button>
        </div>

        <form className="index-card" onSubmit={handleSubmit}>
          <label className="section-label" htmlFor="yt-url-input">
            Add YouTube Video
          </label>
          <div className="input-row">
            <input
              id="yt-url-input"
              type="url"
              placeholder="https://youtube.com/watch?v=..."
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              disabled={indexing}
              required
            />
            <button type="submit" className="btn-primary btn-compact" disabled={indexing || !url.trim()}>
              {indexing ? <Loader2 size={16} className="spin" /> : <Plus size={16} />}
              <span>{indexing ? "Working" : "Index"}</span>
            </button>
          </div>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={replaceExisting}
              onChange={(e) => setReplaceExisting(e.target.checked)}
              disabled={indexing}
            />
            <span>Re-index if already stored</span>
          </label>

          {jobStatus && (
            <div className={`job-pill ${jobStatus === "completed" ? "done" : ""}`}>
              {jobStatus === "completed" ? (
                <CheckCircle2 size={14} />
              ) : (
                <Loader2 size={14} className="spin" />
              )}
              <span>{STATUS_LABELS[jobStatus] || jobStatus}</span>
            </div>
          )}
          {error && (
            <div className="inline-error" role="alert">
              <span>{error}</span>
              <button
                type="button"
                className="inline-error-close"
                onClick={() => setError("")}
                aria-label="Dismiss error"
              >
                <X size={13} />
              </button>
            </div>
          )}
        </form>

        <div className="library-section">
          <div className="library-header">
            <span className="section-label">Knowledge Library</span>
            <span className="count-badge">{videos.length}</span>
          </div>

          <button
            type="button"
            className={`scope-card ${selectedVideoId === null ? "active" : ""}`}
            onClick={() => {
              onSelectVideo(null);
              onClose();
            }}
          >
            <div className="scope-icon">
              <Layers size={18} />
            </div>
            <div className="scope-info">
              <strong>All Indexed Videos</strong>
              <span>Cross-video semantic search</span>
            </div>
          </button>

          <div className="video-list">
            {videos.length === 0 ? (
              <div className="empty-library">
                <Film size={24} />
                <p>No videos indexed yet. Paste a YouTube link above to begin.</p>
              </div>
            ) : (
              videos.map((vid) => {
                const meta = videoMeta[vid] || {
                  videoId: vid,
                  title: `YouTube Video (${vid})`,
                  author: "",
                  thumbnail: `https://i.ytimg.com/vi/${vid}/mqdefault.jpg`,
                };
                const active = selectedVideoId === vid;

                return (
                  <div
                    key={vid}
                    className={`video-card ${active ? "active" : ""}`}
                    onClick={() => {
                      onSelectVideo(vid);
                      onClose();
                    }}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        onSelectVideo(vid);
                        onClose();
                      }
                    }}
                  >
                    <img
                      src={meta.thumbnail}
                      alt={meta.title}
                      className="video-thumb"
                      loading="lazy"
                    />
                    <div className="video-card-body">
                      <div className="video-title" title={meta.title}>
                        {meta.title}
                      </div>
                      <div className="video-sub">
                        {meta.author ? `${meta.author} • ` : ""}
                        <code>{vid}</code>
                      </div>
                      <div className="video-card-actions">
                        <button
                          type="button"
                          className="chip-btn"
                          onClick={(e) => {
                            e.stopPropagation();
                            onOpenPlayer(vid, 0);
                          }}
                          title="Watch video"
                        >
                          <Play size={12} /> Watch
                        </button>
                        <button
                          type="button"
                          className="chip-btn"
                          onClick={(e) => {
                            e.stopPropagation();
                            onQuickSummarize(vid);
                            onClose();
                          }}
                          title="Summarize this video"
                        >
                          <Sparkles size={12} /> Summarize
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </aside>
    </>
  );
}
