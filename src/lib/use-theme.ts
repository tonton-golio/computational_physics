'use client';

import { useSyncExternalStore } from 'react';
import { DARK_THEME, LIGHT_THEME } from './canvas-theme';

export type Theme = 'light' | 'dark';

export function resolveInitialTheme(): Theme {
  if (typeof window === 'undefined') return 'dark';

  const attr = document.documentElement.getAttribute('data-theme');
  if (attr === 'light' || attr === 'dark') return attr;

  try {
    const saved = localStorage.getItem('theme');
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    // Storage may be disabled. Fall back to the system preference.
  }

  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

export function applyTheme(theme: Theme) {
  document.documentElement.setAttribute('data-theme', theme);
  document.documentElement.classList.toggle('dark', theme === 'dark');
  document.documentElement.style.colorScheme = theme;
  try {
    localStorage.setItem('theme', theme);
  } catch {
    // Still apply the theme for this page.
  }
}

// A lesson can display many plots. Share one observer and read the current
// value synchronously so canvas paint and DOM tokens change together.
const listeners = new Set<() => void>();
let observer: MutationObserver | undefined;
function subscribe(listener: () => void) {
  if (!observer) {
    observer = new MutationObserver(() => listeners.forEach((notify) => notify()));
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });
  }
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
    if (!listeners.size) {
      observer?.disconnect();
      observer = undefined;
    }
  };
}

export function useTheme(): Theme {
  return useSyncExternalStore(subscribe, resolveInitialTheme, () => 'dark' as const);
}

export function useCanvasTheme() {
  return useTheme() === 'light' ? LIGHT_THEME : DARK_THEME;
}
