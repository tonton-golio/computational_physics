/** Wigner density for a photon number state in quadratures of vacuum variance 1/2. */
export function fockWigner(n: number, x: number, p: number): number {
  const r2 = x * x + p * p;
  // Evaluate L_n(2r²) by the three-term Laguerre recurrence.
  let previous = 0;
  let current = 1;
  for (let k = 1; k <= n; k++) {
    const next = ((2 * k - 1 - 2 * r2) * current - (k - 1) * previous) / k;
    previous = current;
    current = next;
  }
  return ((n % 2 === 0 ? 1 : -1) * current * Math.exp(-r2)) / Math.PI;
}
