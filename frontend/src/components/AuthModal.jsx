import { useState } from "react";
import { KeyRound, Loader2 } from "lucide-react";

export default function AuthModal({ open, onSubmit, error }) {
  const [apiKey, setApiKey] = useState("");
  const [submitting, setSubmitting] = useState(false);

  if (!open) {
    return null;
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!apiKey.trim() || submitting) {
      return;
    }
    setSubmitting(true);
    try {
      await onSubmit(apiKey.trim());
      setApiKey("");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="modal-overlay">
      <form className="modal-card" onSubmit={handleSubmit}>
        <div className="modal-icon">
          <KeyRound size={22} />
        </div>
        <h2>Unlock You_Short Workspace</h2>
        <p>This deployment requires an API access key to create a signed session.</p>
        <input
          type="password"
          placeholder="Enter API access key"
          value={apiKey}
          onChange={(e) => setApiKey(e.target.value)}
          autoFocus
          required
        />
        {error && <p className="inline-error">{error}</p>}
        <button type="submit" className="btn-primary full-width" disabled={submitting || !apiKey.trim()}>
          {submitting ? <Loader2 size={16} className="spin" /> : null}
          <span>{submitting ? "Verifying..." : "Continue"}</span>
        </button>
      </form>
    </div>
  );
}
