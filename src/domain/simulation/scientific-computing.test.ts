import { describe, expect, it } from 'vitest';
import {
  projectOntoPlane,
  qrStep,
  rosenbrock,
  rosenbrockGradient,
  rosenbrockHessian,
  stepRosenbrock,
} from './scientific-computing';

describe('scientific computing experiments', () => {
  it('preserves the trace and isolates the real eigenvalue of the QR example', () => {
    let a = [
      [4, 1, 2],
      [2, 3, 1],
      [1, 2, 2],
    ];
    for (let i = 0; i < 30; i++) {
      a = qrStep(a);
      expect(a[0][0] + a[1][1] + a[2][2]).toBeCloseTo(9, 12);
    }
    expect(a[0][0]).toBeCloseTo(6.1409233426, 9);
    expect(Math.hypot(a[1][0], a[2][0])).toBeLessThan(1e-12);
    // The remaining conjugate pair stays in a real 2 × 2 block.
    const discriminant = (a[1][1] - a[2][2]) ** 2 + 4 * a[1][2] * a[2][1];
    expect(discriminant).toBeLessThan(0);
  });

  it('uses the displayed elevation for the residual, independent of the column angle', () => {
    for (const angle of [10, 30, 90]) {
      const projection = projectOntoPlane(angle, 30);
      expect(Math.hypot(...projection.b)).toBeCloseTo(2, 12);
      expect(projection.rNorm).toBeCloseTo(1, 12);
      expect(projection.rDotA1).toBeCloseTo(0, 12);
      expect(projection.rDotA2).toBeCloseTo(0, 12);
    }
  });

  it('matches the Rosenbrock Hessian to gradient differences off the valley floor', () => {
    const h = 1e-5;
    const hessian = rosenbrockHessian(-1, 1.5);
    for (const [j, dx, dy] of [
      [0, h, 0],
      [1, 0, h],
    ]) {
      const plus = rosenbrockGradient(-1 + dx, 1.5 + dy);
      const minus = rosenbrockGradient(-1 - dx, 1.5 - dy);
      for (let i = 0; i < 2; i++) {
        expect(hessian[i][j]).toBeCloseTo((plus[i] - minus[i]) / (2 * h), 6);
      }
    }
  });

  it('descends to the Rosenbrock minimum even from an indefinite Hessian', () => {
    let point: [number, number] = [-1, 1.5];
    for (let i = 0; i < 50; i++) {
      const next = stepRosenbrock(...point);
      if (!next) break;
      expect(rosenbrock(...next)).toBeLessThan(rosenbrock(...point));
      point = next;
    }
    expect(point[0]).toBeCloseTo(1, 8);
    expect(point[1]).toBeCloseTo(1, 8);
  });
});
