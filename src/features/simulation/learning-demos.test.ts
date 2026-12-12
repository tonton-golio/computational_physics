import { describe, expect, it } from 'vitest';
import { latentPoint } from '@/components/visualization/advanced-deep-learning/AttentionAndTrainingDemos';
import { gradientMagnitudes } from '@/components/visualization/applied-machine-learning/BackpropBlameGame';
import {
  advanceMixture,
  compareSamples,
  initialMixture,
  MAX_EPOCH,
  observeMixture,
} from '@/domain/simulation/gan-distribution';

describe('latent interpolation', () => {
  it('passes through both marked endpoints and the center', () => {
    expect(latentPoint(0)).toEqual({ x: -2, y: 0.4 });
    expect(latentPoint(0.5).x).toBe(0);
    expect(latentPoint(0.5).y).toBeCloseTo(0.05, 12);
    expect(latentPoint(1).x).toBe(2);
    expect(latentPoint(1).y).toBeCloseTo(-0.3, 12);
  });
});

describe('gradient flow', () => {
  const hidden = { size: 4, activation: 'relu' as const, detached: false };
  const input = { ...hidden, size: 2 };
  const output = { ...hidden, size: 1 };

  it('stops gradients at the detached hidden output and keeps the downstream signal', () => {
    const layers = [input, hidden, hidden, output];
    const connected = gradientMagnitudes(layers, 1);
    expect(connected[0]).toBeGreaterThan(0);
    expect(gradientMagnitudes([input, { ...hidden, detached: true }, hidden, output], 1)).toEqual([
      0,
      0,
      connected[2],
      connected[3],
    ]);
  });

  it('compounds changes to local slopes without disconnecting the network', () => {
    const sigmoid = { ...hidden, activation: 'sigmoid' as const };
    const reluGradient = gradientMagnitudes([input, hidden, hidden, output], 1)[0];
    const sigmoidGradient = gradientMagnitudes([input, sigmoid, sigmoid, output], 1)[0];
    expect(sigmoidGradient / reluGradient).toBeCloseTo((0.2 / 0.5) ** 2);
    expect(gradientMagnitudes([input, hidden, hidden, output], 2)[0]).toBeCloseTo(2 * reluGradient);
  });
});

describe('distribution matching', () => {
  it('measures transport in sample units, independent of ordering and bin width', () => {
    expect(compareSamples([3, 1, 5], [1, 5, 3]).wasserstein).toBe(0);
    expect(compareSamples([3, 1, 5], [15, 11, 13]).wasserstein).toBe(10);
    const { diversity, wasserstein } = compareSamples([0, 1, 2], [4, 0, 1]);
    expect(diversity).toBeCloseTo((4 + 3 + 1) / 3);
    expect(wasserstein).toBeCloseTo(2 / 3);
  });

  it('measures the visible samples and preserves earlier epochs when collapse is toggled', () => {
    const state = advanceMixture(initialMixture(), false, 150);
    const before = observeMixture(state, false).metrics;
    const collapsed = observeMixture(state, true).metrics;
    expect(collapsed.diversity).toBeLessThan(before.diversity);
    expect(collapsed.wasserstein).toBeGreaterThan(before.wasserstein);
    const next = advanceMixture(state, true, 5);
    expect(next.history.slice(0, 150)).toEqual(state.history);
    expect(next.history[150]).toEqual(collapsed);
    expect(advanceMixture(next, true, 100).history).toHaveLength(MAX_EPOCH);
  });
});
