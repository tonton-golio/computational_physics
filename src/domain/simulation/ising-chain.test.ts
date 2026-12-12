import { expect, it } from 'vitest';
import { chainMagnetization } from './ising-chain';

it('has zero magnetization at zero field and finite temperature', () => {
  for (const beta of [0.1, 1, 3]) {
    expect(chainMagnetization(beta, 0)).toBe(0);
    const m = chainMagnetization(beta, 0.1);
    expect(m).toBeGreaterThan(0);
    expect(m).toBeLessThan(1);
    expect(chainMagnetization(beta, -0.1)).toBe(-m);
  }
});

it('reduces to independent spins in the absence of coupling', () => {
  expect(chainMagnetization(1.2, 0.4, 0)).toBeCloseTo(Math.tanh(1.2 * 0.4), 14);
});
