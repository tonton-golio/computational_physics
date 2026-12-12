import { describe, expect, it } from 'vitest';
import { fitLineOnGrid } from './chi-square';

describe('chi-square grid search', () => {
  const x = [-1, 0, 1];
  const y = [2, 5, 6];
  const fit = (sigma: number) => fitLineOnGrid(x, y, sigma, [1, 2], [4, 5]);

  it('uses the known noise variance and reports the root mean squared residual', () => {
    const result = fit(0.5);
    expect(result.chiSquare).toEqual([
      [12, 16],
      [4, 8],
    ]);
    expect(result.slope).toBe(2);
    expect(result.intercept).toBe(4);
    expect(result.minimum).toBe(4);
    expect(result.rmse).toBeCloseTo(Math.sqrt(1 / 3), 12);
  });

  it('scales chi-square but leaves the fit and its RMSE unchanged when sigma doubles', () => {
    const original = fit(0.5);
    const doubled = fit(1);
    expect(doubled.minimum).toBe(original.minimum / 4);
    expect(doubled.slope).toBe(original.slope);
    expect(doubled.intercept).toBe(original.intercept);
    expect(doubled.rmse).toBe(original.rmse);
  });
});
