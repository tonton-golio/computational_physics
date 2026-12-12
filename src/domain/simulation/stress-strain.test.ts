import { expect, it } from 'vitest';
import { stressStrainCurve } from './stress-strain';

it('matches the 0.2% offset at yield and increases monotonically below the elastic line', () => {
  for (const exponent of [2, 8, 20]) {
    const curve = stressStrainCurve(200, 0.3, exponent, 0.06, 300);
    expect(curve.yieldStrain).toBeCloseTo(0.0035);
    expect(curve.stressAt(curve.yieldStrain)).toBeCloseTo(0.3, 12);
    expect(curve.nonlinear[0]).toBe(0);
    for (let i = 1; i < curve.strain.length; i++) {
      expect(curve.nonlinear[i]).toBeGreaterThan(curve.nonlinear[i - 1]);
      expect(curve.nonlinear[i]).toBeLessThanOrEqual(curve.linear[i] + 1e-12);
    }
  }
});
