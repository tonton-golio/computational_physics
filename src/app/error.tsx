"use client";

export default function Error({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="min-h-[60vh] flex items-center justify-center px-4">
      <div className="w-full max-w-xl rounded-xl border border-[var(--danger-border)] bg-[var(--surface-1)] p-6 text-[var(--text-strong)]">
        <h1 className="utility-title">Something went wrong</h1>
        <p className="mt-2 text-sm text-[var(--text-muted)]">{error.message || "Unexpected application error."}</p>
        <button
          onClick={reset}
          className="primary-link"
        >
          Try again
        </button>
      </div>
    </div>
  );
}
