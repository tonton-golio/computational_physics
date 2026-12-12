import { expect, it } from 'vitest';
import { differenceErrorModel } from './finite-differences';

it('predicts the correct minima for sin at x = 1', () => {
  const model = differenceErrorModel(
    { second: -Math.sin(1), third: -Math.cos(1), fifth: Math.cos(1) },
    1e-12
  );
  for (const [error, h] of [
    [model.forward, model.optimalForward],
    [model.centered, model.optimalCentered],
  ] as const) {
    expect(error(h)).toBeLessThan(error(0.99 * h));
    expect(error(h)).toBeLessThan(error(1.01 * h));
  }
});

it('cancels the cubic truncation term and retains the fifth derivative term', () => {
  const cubic = differenceErrorModel({ second: 6, third: 6, fifth: 0 }, 1e-9);
  expect(cubic.richardson(0.01)).toBeCloseTo(3e-7, 18);
  const quintic = differenceErrorModel({ second: 20, third: 60, fifth: 120 }, 0);
  expect(quintic.richardson(0.125)).toBe(0.125 ** 4 / 4);
});
