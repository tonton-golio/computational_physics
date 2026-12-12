/** Evaluate each candidate line under a known common measurement uncertainty. */
export function fitLineOnGrid(
  x: number[],
  y: number[],
  sigma: number,
  slopes: number[],
  intercepts: number[]
) {
  let minimum = Infinity;
  let slope = slopes[0];
  let intercept = intercepts[0];
  const chiSquare = slopes.map((a) =>
    intercepts.map((b) => {
      let value = 0;
      for (let i = 0; i < x.length; i++) {
        const residual = y[i] - (a * x[i] + b);
        value += (residual / sigma) ** 2;
      }
      if (value < minimum) {
        minimum = value;
        slope = a;
        intercept = b;
      }
      return value;
    })
  );
  const rmse = sigma * Math.sqrt(minimum / x.length);
  return { slopes, intercepts, chiSquare, slope, intercept, minimum, rmse };
}
