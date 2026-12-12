import { mulberry32 } from '@/lib/math';

export type LatticeType = 'square' | 'triangular' | 'honeycomb';

export function generateGrid(size: number, seed: number): number[][] {
  const rand = mulberry32(seed);
  const grid: number[][] = [];
  for (let i = 0; i < size; i++) {
    const row: number[] = [];
    for (let j = 0; j < size; j++) {
      row.push(rand());
    }
    grid.push(row);
  }
  return grid;
}

function getNeighbors(
  i: number,
  j: number,
  size: number,
  lattice: LatticeType
): [number, number][] {
  const neighbors: [number, number][] = [];
  const add = (ni: number, nj: number) => {
    if (ni >= 0 && ni < size && nj >= 0 && nj < size) neighbors.push([ni, nj]);
  };

  switch (lattice) {
    case 'square':
      add(i - 1, j);
      add(i + 1, j);
      add(i, j - 1);
      add(i, j + 1);
      break;
    case 'triangular':
      // 6 neighbors: 4 cardinal + 2 diagonals (offset depends on row parity)
      add(i - 1, j);
      add(i + 1, j);
      add(i, j - 1);
      add(i, j + 1);
      if (i % 2 === 0) {
        add(i - 1, j - 1);
        add(i + 1, j - 1);
      } else {
        add(i - 1, j + 1);
        add(i + 1, j + 1);
      }
      break;
    case 'honeycomb':
      // 3 neighbors: left, right, and one vertical (alternating up/down)
      add(i, j - 1);
      add(i, j + 1);
      if ((i + j) % 2 === 0) {
        add(i - 1, j);
      } else {
        add(i + 1, j);
      }
      break;
  }
  return neighbors;
}

export function findClusters(grid: number[][], p: number, lattice: LatticeType) {
  const size = grid.length;
  const clusterMap: number[][] = Array.from({ length: size }, () => Array(size).fill(-1));
  let clusterId = 0;

  function dfs(startI: number, startJ: number, id: number) {
    const stack: [number, number][] = [[startI, startJ]];
    clusterMap[startI][startJ] = id;
    while (stack.length > 0) {
      const [ci, cj] = stack.pop()!;
      for (const [ni, nj] of getNeighbors(ci, cj, size, lattice)) {
        if (grid[ni][nj] < p && clusterMap[ni][nj] === -1) {
          clusterMap[ni][nj] = id;
          stack.push([ni, nj]);
        }
      }
    }
  }

  for (let i = 0; i < size; i++) {
    for (let j = 0; j < size; j++) {
      if (grid[i][j] < p && clusterMap[i][j] === -1) {
        dfs(i, j, clusterId);
        clusterId++;
      }
    }
  }

  const bottom = new Set(clusterMap[size - 1]);
  const spanning = new Set(clusterMap[0].filter((id) => id >= 0 && bottom.has(id)));
  return { clusterMap, numClusters: clusterId, spanning };
}
