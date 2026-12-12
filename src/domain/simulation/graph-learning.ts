import { clamp } from '@/lib/math';

export type Aggregation = 'mean' | 'sum' | 'max';

/** Include each node itself and count a neighbor across the seam only once. */
export function normalizedRing(size: number, radius: number) {
  const degree = Math.min(size, 2 * radius + 1);
  return Array.from({ length: size }, (_, i) =>
    Array.from({ length: size }, (_, j) => {
      const distance = Math.abs(i - j);
      return Number(Math.min(distance, size - distance) <= radius) / degree;
    })
  );
}

/** Synchronous update: every message comes from the same input layer. */
export function passMessages(features: number[][], neighbors: number[][], rule: Aggregation) {
  return features.map((self, i) => {
    const incoming = neighbors[i];
    if (!incoming.length) return self;
    return self.map((value, k) => {
      const values = incoming.map((j) => features[j][k]);
      const sum = values.reduce((a, b) => a + b, 0);
      const message =
        rule === 'max' ? Math.max(...values) : rule === 'mean' ? sum / values.length : sum;
      return clamp((value + message) / 2, 0, 1);
    });
  });
}

export function meanPairDistance(features: number[][]) {
  let total = 0;
  let pairs = 0;
  features.forEach((v, i) => {
    for (let j = 0; j < i; j++) {
      total += Math.hypot(...v.map((x, k) => x - features[j][k]));
      pairs++;
    }
  });
  return pairs ? total / pairs : 0;
}
