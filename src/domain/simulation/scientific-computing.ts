/** One unshifted QR iteration for the full-rank real square matrix in the demo. */
export function qrStep(matrix: number[][]): number[][] {
  const n = matrix.length;
  const q = matrix.map((row) => row.slice());
  const r = matrix.map(() => Array<number>(n).fill(0));

  // Modified Gram–Schmidt. Only the diagonal and upper triangle of R are populated.
  for (let j = 0; j < n; j++) {
    for (let k = 0; k < j; k++) {
      for (let i = 0; i < n; i++) r[k][j] += q[i][k] * q[i][j];
      for (let i = 0; i < n; i++) q[i][j] -= r[k][j] * q[i][k];
    }
    r[j][j] = Math.hypot(...q.map((row) => row[j]));
    if (r[j][j] === 0) throw new RangeError('QR step requires independent columns');
    for (let i = 0; i < n; i++) q[i][j] /= r[j][j];
  }

  // RQ = Qᵀ A Q preserves the spectrum.
  return r.map((row) => row.map((_, j) => row.reduce((sum, value, k) => sum + value * q[k][j], 0)));
}

/** Project a vector of length two onto two unit columns in the xy plane. */
export function projectOntoPlane(columnAngle: number, elevation: number) {
  const theta = (columnAngle * Math.PI) / 180;
  const phi = (elevation * Math.PI) / 180;
  const a1 = [1, 0, 0];
  const a2 = [Math.cos(theta), Math.sin(theta), 0];
  const inPlane = 2 * Math.cos(phi);
  const b = [inPlane * Math.cos(theta / 2), inPlane * Math.sin(theta / 2), 2 * Math.sin(phi)];

  // The projection bisects the unit columns, so their coefficients are equal.
  // The length of a1 + a2 is twice the cosine of their half-angle.
  const coefficient = inPlane / (2 * Math.cos(theta / 2));
  const bHat = a1.map((v, i) => coefficient * (v + a2[i]));
  const r = b.map((v, i) => v - bHat[i]);
  const rDotA1 = r[0];
  const rDotA2 = r[0] * a2[0] + r[1] * a2[1];
  return {
    a1,
    a2,
    b,
    bHat,
    r,
    rNorm: Math.hypot(...r),
    rDotA1,
    rDotA2,
    x0: coefficient,
    x1: coefficient,
  };
}

type Point = [number, number];

export function rosenbrock(x: number, y: number) {
  return (1 - x) ** 2 + 100 * (y - x * x) ** 2;
}

export function rosenbrockGradient(x: number, y: number): Point {
  const gy = 200 * (y - x * x);
  return [2 * (x - 1) - 2 * x * gy, gy];
}

export function rosenbrockHessian(x: number, y: number): [Point, Point] {
  const hxx = 2 + 800 * x * x - 400 * (y - x * x);
  return [
    [hxx, -400 * x],
    [-400 * x, 200],
  ];
}

/** Damped Newton step with a downhill fallback when the Hessian is indefinite. */
export function stepRosenbrock(x: number, y: number): Point | null {
  const [gx, gy] = rosenbrockGradient(x, y);
  if (Math.hypot(gx, gy) < 1e-10) return null;

  const [[hxx, hxy], [, hyy]] = rosenbrockHessian(x, y);
  const det = hxx * hyy - hxy * hxy;
  let dx = -gx;
  let dy = -gy;
  if (Math.abs(det) > 1e-12) {
    const sx = (hxy * gy - hyy * gx) / det;
    const sy = (hxy * gx - hxx * gy) / det;
    if (gx * sx + gy * sy < 0) {
      dx = sx;
      dy = sy;
    }
  }

  // Armijo sufficient decrease. Never accept an uphill step after exhausting the search.
  const slope = gx * dx + gy * dy;
  const value = rosenbrock(x, y);
  for (let alpha = 1; alpha >= 2 ** -20; alpha /= 2) {
    const next: Point = [x + alpha * dx, y + alpha * dy];
    if (rosenbrock(...next) <= value + 1e-4 * alpha * slope) return next;
  }
  return null;
}
