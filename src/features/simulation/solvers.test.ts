import { describe, expect, it } from 'vitest';
import { solveLotkaVolterra } from '@/domain/simulation/lotka-volterra';
import { runMDPSimulation } from '@/domain/simulation/mdp-simulation';

describe('Lotka–Volterra trajectories', () => {
  const params = { alpha: 2, beta: 1, gamma: 3, delta: 1, x0: 3, y0: 2, dt: 0.125, steps: 3 };

  it('leaves the coexistence equilibrium stationary', () => {
    expect(solveLotkaVolterra(params)).toEqual({
      t: [0, 0.125, 0.25],
      x: [3, 3, 3],
      y: [2, 2, 2],
    });
  });

  it('uses the same initial populations for both Euler increments', () => {
    const { x, y } = solveLotkaVolterra({ ...params, x0: 4, y0: 1 });
    expect(x[1]).toBe(4.5);
    expect(y[1]).toBe(1.125);
  });
});

describe('order processing trials', () => {
  const params = { costPerUnfilled: 1, setupCost: 2, maxUnfilled: 3, alpha: 0.5, timeHorizon: 40 };

  it('charges nothing without arrivals and breaks ties at the first probability', () => {
    const result = runMDPSimulation({ ...params, alpha: 0 });
    expect(result.avgCosts).toEqual(Array(30).fill(0));
    expect(result.optIdx).toBe(0);
  });

  it('repeats seeded trials with the mean between the extrema and picks the minimum', () => {
    const result = runMDPSimulation(params);
    expect(runMDPSimulation(params)).toEqual(result);
    expect(result.probFills[0]).toBe(0.03);
    expect(result.probFills.at(-1)).toBe(0.9);
    result.avgCosts.forEach((value, i) => {
      expect(value).toBeGreaterThanOrEqual(result.minCosts[i]);
      expect(value).toBeLessThanOrEqual(result.maxCosts[i]);
    });
    expect(result.avgCosts[result.optIdx]).toBe(Math.min(...result.avgCosts));
  });
});
