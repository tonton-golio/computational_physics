export function dot(row: number[], vector: number[]) {
  return row.reduce((sum, value, i) => sum + value * vector[i], 0);
}

export function matVecMul(matrix: number[][], vector: number[]): number[] {
  return matrix.map((row) => dot(row, vector));
}

type FactorStep = {
  L: number[][];
  U: number[][];
  action:
    | { kind: 'start' | 'done' }
    | { kind: 'blocked'; column: number }
    | { kind: 'multiplier' | 'eliminate'; row: number; column: number; factor: number };
};

/** Record the unpivoted elimination shown in the lesson, including a failed last pivot. */
export function traceLU(matrix: number[][]): FactorStep[] {
  const upper = matrix.map((row) => row.slice());
  const lower = matrix.map((row, i) => row.map((_, j) => Number(i === j)));
  const steps: FactorStep[] = [];
  function record(action: FactorStep['action']) {
    steps.push({ action, L: lower.map((row) => row.slice()), U: upper.map((row) => row.slice()) });
  }

  record({ kind: 'start' });
  const scale = Math.max(...matrix.flat().map(Math.abs));
  const tolerance = Number.EPSILON * matrix.length * scale;
  for (let column = 0; column < matrix.length; column++) {
    const pivot = upper[column][column];
    if (!Number.isFinite(pivot) || Math.abs(pivot) <= tolerance) {
      record({ kind: 'blocked', column });
      return steps;
    }
    for (let row = column + 1; row < matrix.length; row++) {
      const factor = upper[row][column] / pivot;
      lower[row][column] = factor;
      record({ kind: 'multiplier', row, column, factor });
      upper[row][column] = 0;
      for (let k = column + 1; k < matrix.length; k++) {
        upper[row][k] -= factor * upper[column][k];
      }
      record({ kind: 'eliminate', row, column, factor });
    }
  }
  record({ kind: 'done' });
  return steps;
}

/** Intermediate sums are exposed so the demo can explain each substitution. */
export function solveLU(step: FactorStep, rhs: number[]) {
  if (step.action.kind !== 'done') return null;
  const { L, U } = step;
  const y: number[] = [];
  const x: number[] = Array(rhs.length).fill(0);
  const forward: number[] = [];
  const backward: number[] = [];
  for (let i = 0; i < rhs.length; i++) {
    forward[i] = dot(L[i].slice(0, i), y);
    y[i] = (rhs[i] - forward[i]) / L[i][i];
  }
  for (let i = rhs.length - 1; i >= 0; i--) {
    backward[i] = dot(U[i], x);
    x[i] = (y[i] - backward[i]) / U[i][i];
  }
  return { x, y, forward, backward };
}
