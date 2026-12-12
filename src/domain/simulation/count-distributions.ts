/** Logarithms keep intermediate factorials finite for the large-count demos. */
function logFactorial(n: number) {
  let total = 0;
  for (let i = 2; i <= n; i++) total += Math.log(i);
  return total;
}

export function binomialPMF(k: number, trials: number, p: number): number {
  if (!Number.isInteger(k) || k < 0 || k > trials) return 0;
  if (p === 0) return Number(k === 0);
  if (p === 1) return Number(k === trials);
  const combinations = logFactorial(trials) - logFactorial(k) - logFactorial(trials - k);
  return Math.exp(combinations + k * Math.log(p) + (trials - k) * Math.log1p(-p));
}

export function poissonPMF(k: number, mean: number): number {
  if (!Number.isInteger(k) || k < 0) return 0;
  if (mean === 0) return Number(k === 0);
  return Math.exp(k * Math.log(mean) - mean - logFactorial(k));
}
