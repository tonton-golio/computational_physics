// Unit length, axial stiffness and distributed load. Fixed at x = 0, free at x = 1.
export function exactBarDisplacement(x: number): number {
  return x - (x * x) / 2;
}

export function solveBar(elements: number): { x: number[]; u: number[] } {
  if (!Number.isInteger(elements) || elements < 1) {
    throw new RangeError('The bar needs a positive integer number of elements');
  }

  const h = 1 / elements;
  const x = Array.from({ length: elements + 1 }, (_, i) => i / elements);
  // Solve the assembled tridiagonal equations in two linear passes.
  // Each element contributes h/2 to each end. At an interior node the
  // difference between the two adjacent element forces balances the load h.
  const force = new Array<number>(elements);
  force[elements - 1] = h / 2;
  for (let i = elements - 1; i > 0; i--) {
    force[i - 1] = force[i] + h;
  }

  // With unit axial rigidity each element's axial force equals its displacement slope.
  const u = [0];
  for (let i = 0; i < elements; i++) {
    u.push(u[i] + h * force[i]);
  }
  return { x, u };
}

// Three-point Gauss–Legendre on [0, 1] integrates the squared error (quartic) exactly.
const GAUSS_OFFSET = Math.sqrt(3 / 5) / 2;
const QUADRATURE = [
  [0.5 - GAUSS_OFFSET, 5 / 18],
  [0.5, 8 / 18],
  [0.5 + GAUSS_OFFSET, 5 / 18],
] as const;

export function computeBarL2Error(elements: number): number {
  const { x, u } = solveBar(elements);
  let squaredError = 0;
  for (let i = 0; i < elements; i++) {
    const h = x[i + 1] - x[i];
    for (const [t, weight] of QUADRATURE) {
      const interpolated = u[i] + t * (u[i + 1] - u[i]);
      const error = interpolated - exactBarDisplacement(x[i] + t * h);
      squaredError += h * weight * error ** 2;
    }
  }
  return Math.sqrt(squaredError);
}
