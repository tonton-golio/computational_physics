import { expect, it } from 'vitest';
import { matVecMul } from './linear-algebra';
import { prepareTikhonov } from './regularization';

it('fits a shared amplitude to repeated observations without accumulating penalties', () => {
  const solve = prepareTikhonov([[1], [1]], [1, 2]);
  expect(solve(1)[0]).toBeCloseTo(1, 13);
  expect(solve(2)[0]).toBeCloseTo(0.5, 13);
  expect(solve(1)[0]).toBeCloseTo(1, 13);
  expect(() => solve(0)).toThrow(RangeError);
});

it('splits a ray equally between identical cells and leaves unobserved cells at zero', () => {
  const solve = prepareTikhonov([[1, 1, 0]], [6]);
  const model = solve(1);
  expect(model[0]).toBeCloseTo(2, 13);
  expect(model[1]).toBeCloseTo(2, 13);
  expect(model[2]).toBe(0);
});

it('solves the regularized normal equations for both wide and tall matrices', () => {
  for (const g of [
    [
      [1, 2],
      [3, 4],
      [5, 6],
    ],
    [
      [1, 3, 5],
      [2, 4, 6],
    ],
  ]) {
    const data = g.map((_, i) => i + 1);
    const solve = prepareTikhonov(g, data);
    for (const epsilon of [0.01, 0.1, 1]) {
      const m = solve(epsilon);
      const residual = matVecMul(g, m).map((v, i) => v - data[i]);
      m.forEach((value, j) => {
        const gradient = g.reduce((sum, row, i) => sum + row[j] * residual[i], 0);
        expect(gradient + epsilon ** 2 * value).toBeCloseTo(0, 10);
      });
    }
  }
});
