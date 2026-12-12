import { describe, expect, it } from 'vitest';
import { computeBarL2Error, exactBarDisplacement, solveBar } from './fem-bar';

describe('linear finite elements on a uniformly loaded unit bar', () => {
  it('fixes the left end and applies the half-element load at the free end', () => {
    expect(solveBar(1)).toEqual({ x: [0, 1], u: [0, 0.5] });
    expect(exactBarDisplacement(0.5)).toBe(0.375);
  });

  it.each([2, 3, 16, 63, 64])(
    'matches the analytical solution at every node for %i elements',
    (n) => {
      const { x, u } = solveBar(n);
      expect(x).toHaveLength(n + 1);
      expect(u).toHaveLength(n + 1);
      for (let i = 0; i <= n; i++) {
        expect(x[i]).toBeCloseTo(i / n, 14);
        expect(u[i]).toBeCloseTo(x[i] * (1 - x[i] / 2), 13);
      }
    }
  );

  it('measures the nonzero error inside elements with exact nodes', () => {
    // The squared gap s²(h − s)² / 4 integrates to h⁵ / 120 per element.
    expect(computeBarL2Error(1)).toBeCloseTo(1 / Math.sqrt(120), 13);
    expect(computeBarL2Error(3)).toBeCloseTo(1 / (9 * Math.sqrt(120)), 13);
  });

  it('reduces L² error fourfold on each mesh doubling', () => {
    for (let n = 1; n <= 32; n *= 2) {
      expect(computeBarL2Error(n) / computeBarL2Error(2 * n)).toBeCloseTo(4, 10);
    }
  });

  it.each([0, -1, 1.5, NaN, Infinity])('rejects invalid element count %s', (n) => {
    expect(() => solveBar(n)).toThrow(RangeError);
  });
});
