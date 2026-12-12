import { describe, expect, it } from 'vitest';
import { orbitBounds, solveLotkaVolterra } from '@/domain/simulation/lotka-volterra';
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

  it('tracks the first integral for many periods and reaches the predicted extrema', () => {
    const input = { ...params, x0: 4, y0: 1, dt: 0.01, steps: 10000 };
    const { x, y } = solveLotkaVolterra(input);
    const energy = (a: number, b: number) => a - 3 * Math.log(a) + b - 2 * Math.log(b);
    const initial = energy(4, 1);
    expect(x).toHaveLength(input.steps);
    expect(Math.max(...x.map((a, i) => Math.abs(energy(a, y[i]) - initial)))).toBeLessThan(1e-6);
    const bounds = orbitBounds(input)!;
    expect(Math.min(...x)).toBeCloseTo(bounds.minX, 5);
    expect(Math.max(...x)).toBeCloseTo(bounds.maxX, 5);
    expect(Math.min(...y)).toBeCloseTo(bounds.minY, 5);
    expect(Math.max(...y)).toBeCloseTo(bounds.maxY, 5);
  });

  it('includes stationary bounds and populations outside the old plotting window', () => {
    expect(orbitBounds(params)).toEqual({ minX: 3, maxX: 3, minY: 2, maxY: 2 });
    const { x } = solveLotkaVolterra({ ...params, delta: 0.01, x0: 300, dt: 0.02, steps: 3001 });
    expect(x).toHaveLength(3001);
    expect(x.at(-1)).toBe(300);
  });

  it('leaves extinct species at zero', () => {
    const { x, y } = solveLotkaVolterra({ ...params, x0: 0 });
    expect(x).toEqual([0, 0, 0]);
    expect(y[2]).toBeCloseTo(2 * Math.exp(-0.75), 12);
    expect(solveLotkaVolterra({ ...params, y0: 0 }).x[2]).toBeCloseTo(3 * Math.exp(0.5), 12);
  });

  it('distinguishes unbounded growth from a closed orbit and stops before overflow', () => {
    const input = { ...params, beta: 0, dt: 0.01, steps: 2000 };
    expect(orbitBounds(input)).toBeNull();
    const { x, y, t } = solveLotkaVolterra(input);
    expect(x[100]).toBeCloseTo(3 * Math.exp(2), 8);
    expect(t.length).toBeLessThan(input.steps);
    expect(y.every(Number.isFinite)).toBe(true);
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
