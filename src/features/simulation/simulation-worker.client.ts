'use client';

import { LruCache } from '@/lib/lru-cache';
import type {
  LotkaVolterraParams,
  LotkaVolterraResult,
  MDPSimulationParams,
  MDPSimulationResult,
} from '@/shared/types/simulation';

export type { LotkaVolterraParams, LotkaVolterraResult, MDPSimulationParams, MDPSimulationResult };

const MAX_CACHE_ENTRIES = 120;
const WORKER_TIMEOUT_MS = 15000;

function createSimulationRunner<Params extends Record<string, number>, Result>(
  createWorker: () => Worker
) {
  const cache = new LruCache<Result>(MAX_CACHE_ENTRIES);

  return async (params: Params): Promise<Result> => {
    const key = JSON.stringify(params, Object.keys(params).sort());
    const cached = cache.get(key);
    if (cached !== undefined) return cached;

    const worker = createWorker();
    let timeout: ReturnType<typeof setTimeout> | undefined;
    try {
      const result = await new Promise<Result>((resolve, reject) => {
        timeout = setTimeout(() => reject(new Error('worker timed out')), WORKER_TIMEOUT_MS);
        worker.onmessage = (event: MessageEvent<Result>) => resolve(event.data);
        worker.onerror = (error) => reject(new Error(error.message || 'worker error'));
        worker.postMessage(params);
      });
      cache.set(key, result);
      return result;
    } finally {
      clearTimeout(timeout);
      worker.terminate();
    }
  };
}

// Keep the literal URLs at the Worker call sites so Next can bundle each entry point.
export const runLotkaVolterraWorker = createSimulationRunner<
  LotkaVolterraParams,
  LotkaVolterraResult
>(() => new Worker(new URL('../../workers/simulation/lotka-volterra.worker.ts', import.meta.url)));

export const runMDPSimulationWorker = createSimulationRunner<
  MDPSimulationParams,
  MDPSimulationResult
>(() => new Worker(new URL('../../workers/simulation/mdp-simulation.worker.ts', import.meta.url)));
