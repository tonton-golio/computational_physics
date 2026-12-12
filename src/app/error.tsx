'use client';

import Link from 'next/link';

export default function Error({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="min-h-[60vh] flex items-center justify-center px-4">
      <div className="utility-sheet">
        <p className="machine chapter">Runtime error</p>
        <h1 className="utility-title">This page could not load</h1>
        <p className="mt-2 text-sm text-[var(--text-muted)]">
          Retry the request or return to the topic index. {error.digest && <>Error ID {error.digest}</>}
        </p>
        <button onClick={reset} className="primary-link">
          Try again
        </button>
        <Link href="/topics" className="reading-link ml-4">Topics</Link>
      </div>
    </div>
  );
}
