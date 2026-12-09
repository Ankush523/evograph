"use client";

type Props = {
  online: boolean;
  checking: boolean;
  message?: string | null;
  onRetry: () => void;
};

export function BackendBanner({ online, checking, message, onRetry }: Props) {
  if (online) return null;

  return (
    <div className="backend-banner" role="alert">
      <div className="page-container backend-banner__inner">
        <div className="backend-banner-text">
          <strong>Backend disconnected</strong>
          <span>
            {message ??
              "FastAPI on port 8000 is not reachable. The dashboard will keep your last graph; actions are paused."}
          </span>
        </div>
        <button type="button" className="btn btn--sm btn--primary" disabled={checking} onClick={onRetry}>
          {checking ? "Retrying…" : "Retry connection"}
        </button>
      </div>
    </div>
  );
}