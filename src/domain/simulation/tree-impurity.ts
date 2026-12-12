/** Class proportions for the binary tree examples. Empty children carry zero weight. */
function positiveFraction(labels: number[]) {
  return labels.length ? labels.reduce((a, b) => a + b, 0) / labels.length : 0;
}

export function giniImpurity(labels: number[]) {
  const p = positiveFraction(labels);
  return 1 - p * p - (1 - p) * (1 - p);
}

export function binaryEntropy(labels: number[]) {
  const p = positiveFraction(labels);
  return p === 0 || p === 1 ? 0 : -(p * Math.log2(p) + (1 - p) * Math.log2(1 - p));
}
