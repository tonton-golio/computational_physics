import { it, expect } from 'vitest';
import { passMessages, meanPairDistance, normalizedRing } from './graph-learning';
import { binaryEntropy, giniImpurity } from './tree-impurity';

it('wraps around a ring without duplicating edges on small rings', () => {
  expect(normalizedRing(6, 1)[0]).toEqual([1 / 3, 1 / 3, 0, 0, 0, 1 / 3]);
  expect(normalizedRing(6, 4)[0]).toEqual(Array(6).fill(1 / 6));
});

it('reads one layer synchronously and halves the distance between two leaves', () => {
  const edges = [[1, 2], [0], [0], []];
  const initial = [[0], [1], [0.5], [1]];
  const output = passMessages(initial, edges, 'mean');
  expect(output).toEqual([[0.375], [0.5], [0.25], [1]]);
  expect(meanPairDistance(output.slice(1, 3))).toBe(0.25);
  expect(initial[0]).toEqual([0]);
  expect(passMessages(initial, edges, 'max')[0]).toEqual([0.5]);
  expect(passMessages(initial, edges, 'sum')[0]).toEqual([0.75]);
});

it('combines coordinates independently, clips sums and ignores message order', () => {
  const input = [
    [0.5, 0],
    [1, 0.5],
    [1, 0.25],
  ];
  const forward = passMessages(input, [[1, 2], [0], [0]], 'sum');
  expect(forward[0]).toEqual([1, 0.375]);
  expect(passMessages(input, [[2, 1], [0], [0]], 'sum')).toEqual(forward);
});

it('scores pure and empty branches as zero and measures binary entropy in bits', () => {
  for (const labels of [[], [0], [1, 1]]) {
    expect(giniImpurity(labels)).toBe(0);
    expect(binaryEntropy(labels)).toBe(0);
  }
  expect(giniImpurity([0, 1])).toBe(0.5);
  expect(binaryEntropy([0, 1])).toBe(1);
});
