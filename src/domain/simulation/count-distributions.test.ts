import { expect, it } from 'vitest';
import { binomialPMF, poissonPMF } from './count-distributions';
import { fockWigner } from './fock-state';

it('handles deterministic counts and impossible observations', () => {
  expect(binomialPMF(0, 40, 0)).toBe(1);
  expect(binomialPMF(40, 40, 1)).toBe(1);
  expect(binomialPMF(41, 40, 0.3)).toBe(0);
  expect(poissonPMF(0, 0)).toBe(1);
  expect(poissonPMF(1, 0)).toBe(0);
});

it('preserves total probability and mean even above the factorial overflow threshold', () => {
  for (const pmf of [(k: number) => binomialPMF(k, 200, 0.25), (k: number) => poissonPMF(k, 50)]) {
    const probabilities = Array.from({ length: 201 }, (_, k) => pmf(k));
    expect(probabilities.reduce((s, p) => s + p, 0)).toBeCloseTo(1, 11);
    expect(probabilities.reduce((s, p, k) => s + k * p, 0)).toBeCloseTo(50, 9);
  }
});

it('preserves Fock parity and the first radial node in both phase space plots', () => {
  expect(fockWigner(0, 0, 0)).toBeCloseTo(1 / Math.PI, 14);
  expect(fockWigner(3, 0, 0)).toBeCloseTo(-1 / Math.PI, 14);
  expect(fockWigner(1, 0, Math.SQRT1_2)).toBeCloseTo(0, 14);
  expect(fockWigner(2, 1, 0)).toBeCloseTo(-Math.exp(-1) / Math.PI, 14);
});
