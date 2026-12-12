import { afterEach, expect, it, vi } from 'vitest';
import { runMDPSimulationWorker } from './simulation-worker.client';

const params = { setupCost: 2, costPerUnfilled: 3, maxUnfilled: 4, alpha: 0.3, timeHorizon: 5 };

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('caches successful results across parameter order and terminates the worker', async () => {
  const result = { probFills: [0.03], avgCosts: [2], minCosts: [1], maxCosts: [3], optIdx: 0 };
  const terminate = vi.fn();
  const worker = { terminate, postMessage: vi.fn(), onmessage: vi.fn() };
  worker.postMessage.mockImplementation(() => worker.onmessage({ data: result }));
  vi.stubGlobal(
    'Worker',
    vi.fn(() => worker)
  );

  expect(await runMDPSimulationWorker(params)).toEqual(result);
  const { alpha, ...rest } = params;
  expect(await runMDPSimulationWorker({ alpha, ...rest })).toEqual(result);
  expect(worker.postMessage).toHaveBeenCalledExactlyOnceWith(params);
  expect(terminate).toHaveBeenCalledTimes(1);
});

it('terminates on timeout and retries failed requests without caching errors', async () => {
  vi.useFakeTimers();
  const worker = { terminate: vi.fn(), postMessage: vi.fn(), onerror: vi.fn() };
  vi.stubGlobal(
    'Worker',
    vi.fn(() => worker)
  );
  const other = { ...params, timeHorizon: 6 };
  const first = expect(runMDPSimulationWorker(other)).rejects.toThrow('timed out');
  await vi.runAllTimersAsync();
  await first;
  const second = runMDPSimulationWorker(other);
  worker.onerror({ message: 'unavailable' });
  await expect(second).rejects.toThrow('unavailable');
  expect(worker.terminate).toHaveBeenCalledTimes(2);
  expect(vi.getTimerCount()).toBe(0);
});
