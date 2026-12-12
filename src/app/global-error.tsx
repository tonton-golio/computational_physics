'use client';

import './globals.css';

export default function GlobalError({ error }: { error: Error & { digest?: string } }) {
  return (
    <html lang="en">
      <body>
        <div className="min-h-screen flex items-center justify-center bg-[var(--background)] px-4">
          <div className="utility-sheet">
            <p className="machine chapter">Startup error</p>
            <h1 className="utility-title">Application failed to load</h1>
            <p className="mt-2 text-sm text-[var(--text-muted)]">
              Reload the page to try again. {error.digest && <>Error ID {error.digest}</>}
            </p>
          </div>
        </div>
      </body>
    </html>
  );
}
