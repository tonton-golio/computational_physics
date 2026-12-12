import { it, expect } from 'vitest';
import { matVecMul, solveLU, traceLU } from './linear-algebra';

it('keeps the original and the multiplier step intact while eliminating a column', () => {
  const steps = traceLU([
    [1, 4, 12],
    [5, 4, 2],
    [9, 5, 67],
  ]);
  expect(steps[0].L[1][0]).toBe(0);
  expect(steps[1].L[1][0]).toBe(5);
  expect(steps[1].U[1][0]).toBe(5);
  expect(steps[2].U[1]).toEqual([0, -16, -58]);
});

it('reuses the factors with a scaled right-hand side even for small units', () => {
  const matrix = [
    [2e-15, 1e-15],
    [1e-15, 2e-15],
  ];
  const end = traceLU(matrix).at(-1)!;
  for (const k of [1, 2]) {
    const rhs = [4e-15 * k, 5e-15 * k];
    const { x } = solveLU(end, rhs)!;
    expect(x[0]).toBeCloseTo(k, 12);
    expect(x[1]).toBeCloseTo(2 * k, 12);
    matVecMul(matrix, x).forEach((value, i) => expect(value).toBeCloseTo(rhs[i], 27));
  }
});

it('stops at a zero pivot, including the final one, before substitution', () => {
  for (const [column, matrix] of [
    [
      [0, 1],
      [1, 1],
    ],
    [
      [2, 4],
      [1, 2],
    ],
  ].entries()) {
    const end = traceLU(matrix).at(-1)!;
    expect(end.action).toEqual({ kind: 'blocked', column });
    expect(solveLU(end, [1, 2])).toBeNull();
  }
});
