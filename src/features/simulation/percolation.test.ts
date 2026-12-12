import { describe, expect, it } from 'vitest';
import { findClusters, generateGrid } from './percolation';

describe('site percolation', () => {
  const grid = generateGrid(30, 42);

  it('reuses the same occupation thresholds as the probability changes', () => {
    expect(generateGrid(30, 42)).toEqual(grid);
    expect(generateGrid(30, 43)).not.toEqual(grid);
    const low = findClusters(grid, 0.59, 'square');
    const high = findClusters(grid, 0.63, 'square');
    expect(low.numClusters).toBe(47);
    expect(low.spanning.size).toBe(0);
    const occupied = high.clusterMap.flat();
    expect(low.clusterMap.flat().every((id, i) => id < 0 || occupied[i] >= 0)).toBe(true);
  });

  for (const lattice of ['square', 'triangular', 'honeycomb'] as const) {
    it(`has no empty crossing and a single full cluster on the ${lattice} lattice`, () => {
      const empty = findClusters(grid, 0, lattice);
      expect(empty.numClusters).toBe(0);
      expect(empty.spanning.size).toBe(0);
      const full = findClusters(grid, 1, lattice);
      expect(full.numClusters).toBe(1);
      expect(full.spanning.size).toBe(1);
    });
  }

  it('counts distinct spanning clusters, excluding the vacant background', () => {
    const sample = [
      [0, 0.5, 0],
      [0, 1, 0],
      [0, 1, 0],
    ];
    expect(findClusters(sample, 0.5, 'square').spanning.size).toBe(2);
    expect(findClusters(sample, 0.51, 'square').spanning.size).toBe(1);
  });

  it('uses staggered triangular rows and alternating vertical honeycomb bonds', () => {
    const diagonal = [
      [1, 0],
      [0, 1],
    ];
    expect(findClusters(diagonal, 0.5, 'square').numClusters).toBe(2);
    expect(findClusters(diagonal, 0.5, 'triangular').numClusters).toBe(1);
    expect(
      findClusters(
        [
          [0, 1],
          [0, 1],
        ],
        0.5,
        'honeycomb'
      ).spanning.size
    ).toBe(0);
    expect(
      findClusters(
        [
          [1, 0],
          [1, 0],
        ],
        0.5,
        'honeycomb'
      ).spanning.size
    ).toBe(1);
  });
});
