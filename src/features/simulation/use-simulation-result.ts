'use client';

import { useEffect, useState } from 'react';

/** Pass stable runners and memoized parameters. Only show output for the current inputs. */
export function useSimulationResult<P, T>(
  params: P,
  worker: (params: P) => Promise<T>,
  fallback: (params: P) => T
): T | null {
  const [result, setResult] = useState<{ params: P; value: T } | null>(null);
  useEffect(() => {
    let active = true;
    const timeout = window.setTimeout(async () => {
      try {
        const value = await worker(params);
        if (active) setResult({ params, value });
      } catch {
        if (active) setResult({ params, value: fallback(params) });
      }
    }, 80);
    return () => {
      active = false;
      window.clearTimeout(timeout);
    };
  }, [params, worker, fallback]);
  return result && result.params === params ? result.value : null;
}
