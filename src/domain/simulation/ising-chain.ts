/** Infinite-chain magnetization per spin, with k_B = 1.
 * Differentiate log(lambda_max) with respect to beta*h. The determinant
 * of the transfer matrix is independent of the field. */
export function chainMagnetization(beta: number, field: number, coupling = 1): number {
  const s = Math.sinh(beta * field);
  return s / Math.hypot(s, Math.exp(-2 * beta * coupling));
}
