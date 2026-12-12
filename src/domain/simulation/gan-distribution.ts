import { gaussianPair, mulberry32 } from '@/lib/math';

const TARGET_MEANS = [-2, 1, 3.5];
const TARGET_STDS = [0.4, 0.5, 0.3];
export const MAX_EPOCH = 200;

interface Mixture {
  means: number[];
  stds: number[];
}

function sampleMixture({ means, stds }: Mixture, seed: number, collapse: boolean) {
  const rng = mulberry32(seed);
  return Array.from({ length: 300 }, () => {
    const index = collapse ? 0 : Math.floor(rng() * means.length);
    return means[index] + gaussianPair(rng)[0] * stds[index];
  });
}

export const targetSamples = sampleMixture({ means: TARGET_MEANS, stds: TARGET_STDS }, 9999, false);

export function compareSamples(target: number[], generated: number[]) {
  const n = generated.length;
  if (n < 2 || target.length !== n) {
    throw new RangeError('Expected two equally sized samples with at least two values each');
  }
  // In one dimension the optimal transport pairs observations in sorted order.
  const real = [...target].sort((a, b) => a - b);
  const fake = [...generated].sort((a, b) => a - b);
  let cost = 0;
  let pairDistance = 0;
  for (let i = 0; i < n; i++) {
    cost += Math.abs(real[i] - fake[i]);
    // Each sorted value contributes positively to i pairs and negatively to n-1-i.
    pairDistance += (2 * i + 1 - n) * fake[i];
  }
  return { wasserstein: cost / n, diversity: (2 * pairDistance) / (n * (n - 1)) };
}

interface TrainingState extends Mixture {
  history: ReturnType<typeof compareSamples>[];
}

export function initialMixture(): TrainingState {
  return { means: [0, 0, 0], stds: [1.5, 1.5, 1.5], history: [] };
}

export function observeMixture(state: TrainingState, collapse: boolean) {
  const samples = sampleMixture(state, state.history.length * 73 + 11, collapse);
  return { samples, metrics: compareSamples(targetSamples, samples) };
}

// Each step nudges the mixture toward known targets, independently of the diagnostics.
export function advanceMixture(state: TrainingState, collapse: boolean, steps: number) {
  let next = state;
  for (let i = 0; i < steps && next.history.length < MAX_EPOCH; i++) {
    const rng = mulberry32(next.history.length * 137 + 42);
    const { metrics } = observeMixture(next, collapse);
    const means = next.means.map((m, j) => m + 0.02 * (TARGET_MEANS[j] - m) + (rng() - 0.5) * 0.1);
    const stds = next.stds.map((s, j) =>
      Math.max(0.1, s + 0.02 * (TARGET_STDS[j] - s) + (rng() - 0.5) * 0.02)
    );
    next = { means, stds, history: [...next.history, metrics] };
  }
  return next;
}
