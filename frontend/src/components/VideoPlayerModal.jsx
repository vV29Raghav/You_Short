import { ExternalLink, X } from "lucide-react";

export default function VideoPlayerModal({ videoId, startTime = 0, title, onClose }) {
  if (!videoId) {
    return null;
  }

  const seconds = Math.max(0, Math.floor(startTime));
  const embedUrl = `https://www.youtube.com/embed/${encodeURIComponent(videoId)}?start=${seconds}&autoplay=1&rel=0`;
  const watchUrl = `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}&t=${seconds}s`;
  const mins = String(Math.floor(seconds / 60)).padStart(2, "0");
  const secs = String(seconds % 60).padStart(2, "0");

  return (
    <div className="player-panel">
      <div className="player-header">
        <div className="player-title-wrap">
          <span className="timestamp-badge">Playing from {mins}:{secs}</span>
          <strong className="player-title">{title || videoId}</strong>
        </div>
        <div className="player-actions">
          <a
            href={watchUrl}
            target="_blank"
            rel="noreferrer"
            className="btn-ghost btn-sm"
          >
            <ExternalLink size={14} /> Open YouTube
          </a>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close video player"
          >
            <X size={16} />
          </button>
        </div>
      </div>
      <div className="player-frame-wrap">
        <iframe
          key={`${videoId}-${seconds}`}
          src={embedUrl}
          title={title || `YouTube player ${videoId}`}
          allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
          allowFullScreen
        />
      </div>
    </div>
  );
}
