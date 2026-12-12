import { describe, expect, it } from 'vitest';
import { bisect, movingAverage, mulberry32, parkMiller, unitBallFraction } from './math';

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

describe('bisection', () => {
  it('matches the feedback and reference equilibria even for steep repression', () => {
    const netRate = (x: number) => 10 / (1 + x ** 4) - x;
    const equilibrium = bisect(netRate, 0, 10);
    expect(equilibrium).toBeCloseTo(1.533, 3);
    expect(netRate(equilibrium)).toBeCloseTo(0, 12);
  });

  it('accepts a root at either endpoint and rejects an unbracketed interval', () => {
    expect(bisect((x) => x, 0, 1)).toBe(0);
    expect(bisect((x) => x, -1, 0)).toBe(0);
    expect(() => bisect((x) => x ** 2 + 1, -1, 1)).toThrow(RangeError);
  });
});

it('smooths only current and earlier episodes and evicts old samples', () => {
  expect(movingAverage([3,5,1,6], 3)).toEqual([3,4,3,4]);
  expect(movingAverage([-1, 0, 1], 1)).toEqual([-1,0,1]);
  expect(movingAverage([], 2)).toEqual([]);
  expect(() => movingAverage([1], 0)).toThrow(RangeError);
});
