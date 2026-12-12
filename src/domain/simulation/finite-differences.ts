type Derivatives = { second: number; third: number; fifth: number };

/** Leading Taylor terms plus propagation of a per-evaluation absolute error epsilon. */
export function differenceErrorModel(derivatives: Derivatives, epsilon: number) {
  const second = Math.abs(derivatives.second);
  const third = Math.abs(derivatives.third);
  const fifth = Math.abs(derivatives.fifth);

  return {
    forward: (h: number) => (second * h) / 2 + (2 * epsilon) / h,
    centered: (h: number) => (third * h ** 2) / 6 + epsilon / h,
    // (4D(h/2) - D(h))/3 cancels the h² term. The absolute weights sum to 3/h.
    richardson: (h: number) => (fifth * h ** 4) / 480 + (3 * epsilon) / h,
    optimalForward: 2 * Math.sqrt(epsilon / second),
    optimalCentered: Math.cbrt((3 * epsilon) / third),
  };
}
