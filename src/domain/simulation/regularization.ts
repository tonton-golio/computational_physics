function dot(row: number[], vector: number[]) {
  return row.reduce((sum, value, i) => sum + value * vector[i], 0);
}

export function matVecMul(matrix: number[][], vector: number[]): number[] {
  return matrix.map((row) => dot(row, vector));
}

/** Prepare a sweep of ||Gm − d||² + ε² ||m||² for a fixed data set. */
export function prepareTikhonov(g: number[][], data: number[]) {
  const gt = g[0].map((_, j) => g.map((row) => row[j]));
  // For fewer rays than cells, solve (GGᵀ + ε²I)y = d, then m = Gᵀy.
  const dual = g.length < gt.length;
  const rows = dual ? g : gt;
  const gram = rows.map((row, i) => rows.slice(0, i + 1).map((other) => dot(row, other)));
  const rhs = dual ? data : matVecMul(gt, data);

  return (epsilon: number) => {
    if (!(epsilon > 0)) throw new RangeError('Regularization must be positive');
    // Cholesky factorization of the positive definite shifted Gram matrix.
    const lower = gram.map((row) => row.slice());
    const solution = rhs.slice();
    for (let i = 0; i < lower.length; i++) {
      lower[i][i] += epsilon ** 2;
      for (let j = 0; j <= i; j++) {
        let value = lower[i][j];
        for (let k = 0; k < j; k++) value -= lower[i][k] * lower[j][k];
        lower[i][j] = i === j ? Math.sqrt(value) : value / lower[j][j];
      }
      for (let j = 0; j < i; j++) solution[i] -= lower[i][j] * solution[j];
      solution[i] /= lower[i][i];
    }
    for (let i = lower.length - 1; i >= 0; i--) {
      for (let j = i + 1; j < lower.length; j++) solution[i] -= lower[j][i] * solution[j];
      solution[i] /= lower[i][i];
    }
    return dual ? matVecMul(gt, solution) : solution;
  };
}
