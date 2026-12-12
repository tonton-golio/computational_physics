import { describe, expect, it } from 'vitest';
import { unitBallFraction } from './math';

describe('unit ball inside a cube', () => {
  it.each([
    [1, 1],
    [2, Math.PI / 4],
    [3, Math.PI / 6],
    [4, Math.PI ** 2 / 32],
    [5, Math.PI ** 2 / 60],
  ])('matches the analytic fraction in dimension %i', (dimension, fraction) => {
    expect(unitBallFraction(dimension)).toBeCloseTo(fraction, 12);
  });
});
