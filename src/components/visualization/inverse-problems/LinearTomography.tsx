"use client";

import { useState, useMemo } from 'react';
import {
  SimulationPanel,
  SimulationSvg,
  SimulationNote,
  SimulationConfig,
  SimulationMain,
  SimulationLabel,
  Slider,
  CanvasHeatmap,
  swatch,
  tint,
} from '@/components/ui/simulation-standard';
import { matVecMul } from '@/domain/simulation/linear-algebra';
import { prepareTikhonov } from '@/domain/simulation/regularization';
import type { SimulationComponentProps } from '@/shared/types/simulation';

// Two families of diagonal rays enter on successive rows along the sides.
function buildRays(N: number) {
  const rays: { path: [number, number][] }[] = [];
  for (const fromLeft of [true, false]) {
    for (let start = 0; start < N - 1; start++) {
      const path = Array.from({ length: N - start }, (_, i): [number, number] => [
        start + i,
        fromLeft ? i : N - 1 - i,
      ]);
      rays.push({ path });
    }
  }
  return rays;
}

function makeTrueModel(N: number, anomalyRow: number, anomalyCol: number): number[] {
  const m = new Array(N * N).fill(0);
  const anomalyVal = 0.5;

  // Create a centered anomaly
  for (let dr = -1; dr <= 1; dr++) {
    for (let dc = -1; dc <= 1; dc++) {
      const r = anomalyRow + dr;
      const c = anomalyCol + dc;
      if (r >= 0 && r < N && c >= 0 && c < N) {
        m[r * N + c] = anomalyVal;
      }
    }
  }
  return m;
}

function buildG(rays: { path: [number, number][] }[], N: number): number[][] {
  const N2 = N * N;
  return rays.map(ray => {
    const row = new Array(N2).fill(0);
    for (const [r, c] of ray.path) {
      row[r * N + c] = 1;
    }
    return row;
  });
}

// SVG component for ray visualization
function RayGrid({ N, rays, anomalyRow, anomalyCol }: { N: number; rays: { path: [number, number][] }[]; anomalyRow: number; anomalyCol: number }) {
  const cellSize = 20;
  const width = N * cellSize;
  const height = N * cellSize;

  return (
    <SimulationSvg label="Ray paths through the reconstruction grid" viewBox={`0 0 ${width} ${height}`} maxWidth={width}>
      {/* Grid cells */}
      {Array.from({ length: N * N }).map((_, i) => {
        const r = Math.floor(i / N);
        const c = i % N;
        const isAnomaly = Math.abs(r - anomalyRow) <= 1 && Math.abs(c - anomalyCol) <= 1;
        return (
          <rect
            key={i}
            x={c * cellSize}
            y={r * cellSize}
            width={cellSize}
            height={cellSize}
            fill={isAnomaly ? tint(swatch.red, 0.4) : 'transparent'}
            stroke="var(--border)"
            strokeWidth={0.5}
          />
        );
      })}
      {/* Rays */}
      {rays.map((ray, idx) => {
        const isLeft = idx < rays.length / 2;
        const points = ray.path.map(([r, c]) =>
          `${c * cellSize + cellSize / 2},${r * cellSize + cellSize / 2}`
        ).join(' ');
        return (
          <polyline
            key={idx}
            points={points}
            fill="none"
            stroke={isLeft ? swatch.blue : swatch.orange}
            strokeWidth={1.5}
            opacity={0.6}
          />
        );
      })}
      {rays.map(({ path }, i) => (
        <circle
          key={i}
          cx={(path[0][1] + 0.5) * cellSize}
          cy={(path[0][0] + 0.5) * cellSize}
          r={3}
          fill={path[0][1] === 0 ? swatch.blue : swatch.orange}
        />
      ))}
      {/* Anomaly marker */}
      <circle
        cx={anomalyCol * cellSize + cellSize / 2}
        cy={anomalyRow * cellSize + cellSize / 2}
        r={6}
        fill="none"
        stroke={swatch.red}
        strokeWidth={2}
      />
    </SimulationSvg>
  );
}

export default function LinearTomography({}: SimulationComponentProps) {
  const [N, setN] = useState(10);
  const [anomalyRow, setAnomalyRow] = useState(5);
  const [anomalyCol, setAnomalyCol] = useState(5);
  const [epsilon, setEpsilon] = useState(0.1);

  const result = useMemo(() => {
    const rays = buildRays(N);
    const mTrue = makeTrueModel(N, anomalyRow, anomalyCol);
    const G = buildG(rays, N);

    // Forward model with noise
    const dClean = matVecMul(G, mTrue);
    const noise = dClean.map((_, i) => Math.sin(i * 2.3) * 0.02);
    const dObs = dClean.map((d, i) => d + noise[i]);

    // Inversion
    const mPred = prepareTikhonov(G, dObs)(epsilon);

    // Reshape for heatmaps
    const mTrueGrid: number[][] = [];
    const mPredGrid: number[][] = [];
    for (let r = 0; r < N; r++) {
      mTrueGrid.push(mTrue.slice(r * N, (r + 1) * N));
      mPredGrid.push(mPred.slice(r * N, (r + 1) * N));
    }

    return { rays, mTrueGrid, mPredGrid };
  }, [N, anomalyRow, anomalyCol, epsilon]);

  return (
    <SimulationPanel
      title="Linear tomography"
      caption="Each diagonal ray measures a sum over the cells it crosses. Can you reconstruct the hidden anomaly (red) from ray travel times? Move the anomaly to see how ray coverage affects resolution."
    >
      <SimulationConfig>
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div>
            <SimulationLabel>Grid Size: {N}</SimulationLabel>
            <Slider min={6} max={14} step={1} value={[N]} onValueChange={([v]) => {
              setN(v);
              setAnomalyRow((row) => Math.min(row, v - 3));
              setAnomalyCol((col) => Math.min(col, v - 3));
            }} />
          </div>
          <div>
            <SimulationLabel>Anomaly Row: {anomalyRow}</SimulationLabel>
            <Slider min={2} max={N - 3} step={1} value={[anomalyRow]} onValueChange={([v]) => setAnomalyRow(v)} />
          </div>
          <div>
            <SimulationLabel>Anomaly Col: {anomalyCol}</SimulationLabel>
            <Slider min={2} max={N - 3} step={1} value={[anomalyCol]} onValueChange={([v]) => setAnomalyCol(v)} />
          </div>
          <div>
            <SimulationLabel>Smoothing: {epsilon.toFixed(2)}</SimulationLabel>
            <Slider min={0.01} max={1} step={0.01} value={[epsilon]} onValueChange={([v]) => setEpsilon(v)} />
          </div>
        </div>
      </SimulationConfig>

      <SimulationMain>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          {/* Ray visualization */}
          <div className="flex flex-col items-center">
            <h4 className="text-sm font-medium mb-2 text-[var(--text-strong)]">Ray Geometry</h4>
            <RayGrid N={N} rays={result.rays} anomalyRow={anomalyRow} anomalyCol={anomalyCol} />
            <p className="text-xs text-[var(--text-soft)] mt-2 text-center">
              Blue rays enter from the left and orange rays from the right.
            </p>
          </div>

          {/* True model */}
          <div className="flex flex-col items-center">
            <h4 className="text-sm font-medium mb-2 text-[var(--text-strong)]">True Model</h4>
            <CanvasHeatmap
              ariaLabel="Original model"
              data={[{
                z: result.mTrueGrid,
                type: 'heatmap',
                colorscale: 'Flare',
                zmin: 0,
                zmax: 0.5,
                showscale: false,
              }]}
              layout={{
                xaxis: { visible: false },
                yaxis: { visible: false, autorange: 'reversed' as const },
                margin: { t: 0, b: 0, l: 0, r: 0 },
              }}
              style={{ width: 200, height: 200 }}
            />
          </div>

          {/* Predicted model */}
          <div className="flex flex-col items-center">
            <h4 className="text-sm font-medium mb-2 text-[var(--text-strong)]">Reconstructed</h4>
            <CanvasHeatmap
              ariaLabel="Reconstructed model"
              data={[{
                z: result.mPredGrid,
                type: 'heatmap',
                colorscale: 'Flare',
                zmin: 0,
                zmax: 0.5,
                showscale: false,
              }]}
              layout={{
                xaxis: { visible: false },
                yaxis: { visible: false, autorange: 'reversed' as const },
                margin: { t: 0, b: 0, l: 0, r: 0 },
              }}
              style={{ width: 200, height: 200 }}
            />
          </div>
        </div>

      </SimulationMain>
      <SimulationNote>
          <p className="text-xs text-[var(--text-soft)]">
            Both images use the same color range from 0 to 0.5. Values outside this range saturate.
            Compare cells crossed by both families with cells that no ray reaches. The smoothing control penalizes large amplitudes throughout the grid.
          </p>
      </SimulationNote>
    </SimulationPanel>
  );
}
