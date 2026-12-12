import { describe, expect, it } from 'vitest';
import { matrixExp } from '@/components/visualization/eigenvalue/eigen-utils';
import { sampleQuadrature } from '@/components/visualization/quantum-optics/HomodyneTomography';
import { mulberry32 } from '@/lib/math';

describe('matrix exponential', () => {
  it('preserves the sign of a contracting diagonal exponential', () => {
    const result = matrixExp([
      [-12, 0],
      [0, 0],
    ]);
    expect(result[0][0]).toBeCloseTo(Math.exp(-12), 12);
    expect(result[1][1]).toBe(1);
  });

  it('maps a skew-symmetric generator to a rotation even after several turns', () => {
    const angle = 6.5 * Math.PI;
    const rotation = matrixExp([
      [0, -angle],
      [angle, 0],
    ]);
    expect(rotation[0][0]).toBeCloseTo(0, 12);
    expect(rotation[0][1]).toBeCloseTo(-1, 12);
    expect(rotation[1][0]).toBeCloseTo(1, 12);
    expect(rotation[1][1]).toBeCloseTo(0, 12);
  });
});

describe('homodyne quadratures', () => {
  it('projects a coherent displacement with vacuum variance 1/2', () => {
    const q = sampleQuadrature('coherent', Math.PI / 4, 2, 20000, mulberry32(42));
    const mean = q.reduce((sum, x) => sum + x, 0) / q.length;
    const variance = q.reduce((sum, x) => sum + (x - mean) ** 2, 0) / q.length;
    expect(Math.abs(mean - 2)).toBeLessThan(0.02);
    expect(Math.abs(variance - 0.5)).toBeLessThan(0.02);
  });

  it('retains the even cat interference fringes in the momentum marginal', () => {
    const alpha = 2;
    const p = sampleQuadrature('cat', Math.PI / 2, alpha, 20000, mulberry32(42));
    const k = 2 * Math.SQRT2 * alpha;
    // Integrate cos(kp) against exp(−p²) [1 + cos(kp)] and normalize.
    const overlap = Math.exp(-2 * alpha ** 2);
    const expected = (overlap + (1 + overlap ** 4) / 2) / (1 + overlap);
    const observed = p.reduce((sum, x) => sum + Math.cos(k * x), 0) / p.length;
    expect(Math.abs(observed - expected)).toBeLessThan(0.02);
  });
});
