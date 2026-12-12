import { describe, expect, it } from 'vitest';
import { mulberry32, parkMiller, unitBallFraction } from './math';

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

describe('reproducible simulation streams', () => {
  it('preserves the original Mulberry32 draws through 32-bit wraparound', () => {
    const random = mulberry32(42);
    expect(Array.from({ length: 5 }, () => random() * 2 ** 32)).toEqual([
      2581720956, 1925393290, 3661312704, 2876485805, 750819978,
    ]);
  });

  it('replays the Park–Miller sequence independently for each simulation', () => {
    const first = parkMiller(1);
    const second = parkMiller(1);
    const expected = [16807, 282475249, 1622650073].map((n) => n / 2147483647);
    expect(expected.map(() => first())).toEqual(expected);
    expect(second()).toBe(expected[0]);
  });
});
