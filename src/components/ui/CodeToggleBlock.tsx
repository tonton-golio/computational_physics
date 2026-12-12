"use client";

import { useState } from 'react';

interface CodeToggleBlockProps {
  pythonCode: string;
  pseudoCode: string;
}

export function CodeToggleBlock({ pythonCode, pseudoCode }: CodeToggleBlockProps) {
  const [mode, setMode] = useState<'python' | 'pseudocode'>('python');

  return (
    <div className="relative my-4 rounded-lg overflow-hidden bg-[var(--surface-1)] border border-[var(--border-strong)]">
      {/* Toggle tabs */}
      <div className="switch-group">
        {(["python", "pseudocode"] as const).map((language) => (
          <button key={language} aria-pressed={mode === language} onClick={() => setMode(language)}>
            {language}
          </button>
        ))}
      </div>
      <pre className="p-4 overflow-x-auto text-sm text-[var(--foreground)]">
        <code>{mode === 'python' ? pythonCode : pseudoCode}</code>
      </pre>
    </div>
  );
}
