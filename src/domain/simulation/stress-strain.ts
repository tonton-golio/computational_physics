import { bisect, linspace } from '@/lib/math';

export const YIELD_OFFSET = 0.002;

/** Uniaxial Ramberg–Osgood curve with a 0.2% proof strain. */
export function stressStrainCurve(
  modulus: number,
  yieldStress: number,
  exponent: number,
  maxStrain: number,
  intervals: number
) {
  function stressAt(strain: number) {
    // At a given strain the purely elastic stress bounds the nonlinear stress above.
    return bisect(
      (stress) => stress / modulus + YIELD_OFFSET * (stress / yieldStress) ** exponent - strain,
      0,
      2 * modulus * strain
    );
  }
  const strain = linspace(0, maxStrain, intervals + 1);
  return {
    strain,
    linear: strain.map((value) => modulus * value),
    nonlinear: strain.map(stressAt),
    yieldStrain: yieldStress / modulus + YIELD_OFFSET,
    stressAt,
  };
}
