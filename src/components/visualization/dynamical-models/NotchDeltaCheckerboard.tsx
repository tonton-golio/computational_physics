"use client";

import { useState, useMemo } from 'react';
import { mulberry32 } from '@/lib/math';
import {
  SimulationPanel,
  SimulationSvg,
  SimulationLegend,
  SimulationConfig,
  SimulationMain,
  SimulationResults,
  SimulationNote,
  SimulationLabel,
  Slider,
  swatch,
} from '@/components/ui/simulation-standard';
import type { SimulationComponentProps } from '@/shared/types/simulation';

/**
 * NotchDeltaCheckerboard: Lateral inhibition simulation (Notch-Delta signaling).
 *
 * Each cell has a Delta level D_i. Notch activation in cell i is proportional
 * to the average Delta of its neighbors. Notch represses Delta production in
 * the cell itself.
 *
 * dD_i/dt = v * f(D_neighbors) - gamma * D_i
 *
 * Where f is a repressive Hill function: f(S) = 1 / (1 + (S/K)^n)
 * and D_neighbors = average Delta of neighbors.
 *
 * This creates a checkerboard pattern: high-Delta cells next to low-Delta cells.
 */

const GRID_SIZE = 20;

function getNeighbors(row: number, col: number, size: number): Array<[number, number]> {
  const neighbors: Array<[number, number]> = [];
  const dirs = [[-1, 0], [1, 0], [0, -1], [0, 1]];
  for (const [dr, dc] of dirs) {
    const r = row + dr;
    const c = col + dc;
    if (r >= 0 && r < size && c >= 0 && c < size) {
      neighbors.push([r, c]);
    }
  }
  return neighbors;
}

function initGrid(size: number, seed: number): Float64Array {
  const rand = mulberry32(seed);

  const grid = new Float64Array(size * size);
  for (let i = 0; i < grid.length; i++) {
    grid[i] = rand(); // Random initial Delta levels between 0 and 1
  }
  return grid;
}

function simulateStep(
  grid: Float64Array,
  size: number,
  n: number,
  K: number,
  v: number,
  gamma: number,
  dt: number,
): Float64Array {
  const newGrid = new Float64Array(grid.length);

  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      const idx = row * size + col;
      const neighbors = getNeighbors(row, col, size);

      // Average Delta from neighbors (Notch signal)
      let neighborSum = 0;
      for (const [nr, nc] of neighbors) {
        neighborSum += grid[nr * size + nc];
      }
      const avgNeighborDelta = neighborSum / neighbors.length;

      // Hill repression: high neighbor Delta -> low own Delta production
      const hillRepress = 1 / (1 + Math.pow(avgNeighborDelta / K, n));
      const production = v * hillRepress;
      const degradation = gamma * grid[idx];

      newGrid[idx] = Math.max(0, grid[idx] + (production - degradation) * dt);
    }
  }

  return newGrid;
}

function simulateToSteady(
  initialGrid: Float64Array,
  size: number,
  n: number,
  K: number,
  v: number,
  gamma: number,
  totalSteps: number,
): Float64Array {
  let grid = initialGrid;
  const dt = 0.05;

  for (let step = 0; step < totalSteps; step++) {
    grid = simulateStep(grid, size, n, K, v, gamma, dt);
  }

  return grid;
}

function deltaToColor(value: number, maxVal: number): string {
  const t = Math.min(value / Math.max(maxVal, 0.01), 1);
  return `color-mix(in srgb, var(--surface-1), ${swatch.green} ${100 * t}%)`;
}

export default function NotchDeltaCheckerboard({}: SimulationComponentProps) {
  const [hillN, setHillN] = useState(4);
  const [K, setK] = useState(0.5);
  const [steps, setSteps] = useState(200);
  const [seed, setSeed] = useState(42);

  const v = 1.0;
  const gamma = 1.0;

  const { grid, maxVal, patternScore } = useMemo(() => {
    const initial = initGrid(GRID_SIZE, seed);
    const grid = simulateToSteady(initial, GRID_SIZE, hillN, K, v, gamma, steps);

    const maxVal = Math.max(...Array.from(grid));

    // Compute a "checkerboard score": how well neighbors differ
    let totalDiff = 0;
    let count = 0;
    for (let row = 0; row < GRID_SIZE; row++) {
      for (let col = 0; col < GRID_SIZE; col++) {
        const idx = row * GRID_SIZE + col;
        const neighbors = getNeighbors(row, col, GRID_SIZE);
        for (const [nr, nc] of neighbors) {
          totalDiff += Math.abs(grid[idx] - grid[nr * GRID_SIZE + nc]);
          count++;
        }
      }
    }
    const avgRange = maxVal > 0 ? maxVal : 1;
    const patternScore = totalDiff / count / avgRange;

    return { grid, maxVal, patternScore };
  }, [hillN, K, steps, seed]);

  const cellSize = 20;
  const svgSize = GRID_SIZE * cellSize;

  return (
    <SimulationPanel title="Notch-Delta Lateral Inhibition: Checkerboard Pattern">
      <SimulationConfig>
        <div>
          <SimulationLabel>
            Hill coefficient n: {hillN}
          </SimulationLabel>
          <Slider value={[hillN]} onValueChange={([v]) => setHillN(v)} min={1} max={8} step={1} />
        </div>
        <div>
          <SimulationLabel>
            Threshold K: {K.toFixed(2)}
          </SimulationLabel>
          <Slider value={[K]} onValueChange={([v]) => setK(v)} min={0.1} max={1.5} step={0.05} />
        </div>
        <div>
          <SimulationLabel>
            Simulation steps: {steps}
          </SimulationLabel>
          <Slider value={[steps]} onValueChange={([v]) => setSteps(v)} min={10} max={500} step={10} />
        </div>
        <div>
          <SimulationLabel>
            Random seed: {seed}
          </SimulationLabel>
          <Slider value={[seed]} onValueChange={([v]) => setSeed(v)} min={1} max={100} step={1} />
        </div>
      </SimulationConfig>

      <SimulationMain scaleMode="contain">
      <div className="flex justify-center overflow-x-auto">
        <SimulationSvg label="Delta levels across neighboring cells" viewBox={`0 0 ${svgSize} ${svgSize}`} maxWidth={svgSize}>
          {Array.from({ length: GRID_SIZE }, (_, row) =>
            Array.from({ length: GRID_SIZE }, (_, col) => {
              const idx = row * GRID_SIZE + col;
              const val = grid[idx];
              return (
                <rect
                  key={`${row}-${col}`}
                  x={col * cellSize}
                  y={row * cellSize}
                  width={cellSize}
                  height={cellSize}
                  fill={deltaToColor(val, maxVal)}
                  stroke="var(--surface-1)"
                  strokeWidth={0.5}
                />
              );
            })
          )}
        </SimulationSvg>
      </div>

        <SimulationLegend
          low="Low Delta"
          high="High Delta"
          scale={[deltaToColor(0, 1), deltaToColor(0.5, 1), deltaToColor(1, 1)]}
        />
      </SimulationMain>

      <SimulationResults>
        <div className="text-sm text-[var(--text-muted)]">
          Pattern score: <span className="font-mono font-semibold">{patternScore.toFixed(3)}</span>
          <span className="ml-2 text-xs">
            (higher = stronger checkerboard; 1.0 = perfect alternation)
          </span>
        </div>
      </SimulationResults>

      <SimulationNote>
        <p className="font-medium text-[var(--text-strong)] mb-1">What to notice</p>
        <p>
          Each cell&apos;s Delta production is repressed by the Notch signal from its neighbors&apos;
          Delta. The result: if your neighbor is loud (high Delta), you shut up (low Delta).
          With high Hill coefficient (n &ge; 3) and enough simulation steps, a striking
          checkerboard pattern emerges from random initial conditions.
          Try n = 1 to see how the pattern weakens without cooperativity &mdash; the cells can no
          longer make sharp decisions and the pattern becomes blurry.
        </p>
      </SimulationNote>
    </SimulationPanel>
  );
}
