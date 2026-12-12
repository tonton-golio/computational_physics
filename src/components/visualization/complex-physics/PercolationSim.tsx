'use client';

import { useMemo, useState } from 'react';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationMain } from '@/components/ui/simulation-main';
import { Slider } from '@/components/ui/slider';
import {
  SimulationPanel,
  SimulationSettings,
  SimulationConfig,
  SimulationResults,
  SimulationAux,
  SimulationLabel,
  SimulationToggle,
} from '@/components/ui/simulation-panel';
import { generateGrid, findClusters, type LatticeType } from '@/features/simulation/percolation';
import { getCanvasTheme } from '@/lib/canvas-theme';
import { useCanvasPlot } from '@/lib/use-canvas-plot';

const lattices = {
  square: { label: 'Square', z: 4, pc: 0.5927 },
  triangular: { label: 'Triangular', z: 6, pc: 0.5 },
  honeycomb: { label: 'Honeycomb', z: 3, pc: 0.6962 },
};
const options = Object.entries(lattices).map(([value, { label }]) => ({ value, label }));
const probabilities = Array.from({ length: 21 }, (_, i) => i / 20);

function GridCanvas({
  lattice,
  clusters,
}: {
  lattice: LatticeType;
  clusters: ReturnType<typeof findClusters>;
}) {
  const { clusterMap, spanning } = clusters;
  const size = clusterMap.length;
  const { containerRef, canvasRef } = useCanvasPlot((ctx, width, height) => {
    const { grid, series, bg } = getCanvasTheme();
    const colors = [series[0], series[3], series[4], series[5], series[6]];
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, width, height);
    const side = Math.min(width, height);
    ctx.translate((width - side) / 2, (height - side) / 2);

    // Honeycomb sites lie at the vertices of hexagons. Each zigzag row
    // connects vertically to the next row at every other site.
    const honeycomb = lattice === 'honeycomb';
    const triangular = lattice === 'triangular';
    const bond = side / (honeycomb ? size * 1.5 : triangular ? size + 0.5 : size);
    const dx = honeycomb ? (bond * Math.sqrt(3)) / 2 : bond;
    const dy = honeycomb ? 1.5 * bond : triangular ? (bond * Math.sqrt(3)) / 2 : bond;
    ctx.translate(
      (side - dx * (size - 1 + (triangular ? 0.5 : 0))) / 2,
      (side - dy * (size - 1)) / 2
    );

    if (honeycomb) {
      ctx.strokeStyle = grid;
      ctx.lineWidth = Math.max(0.5, bond * 0.12);
      ctx.beginPath();
      for (let i = 0; i < size; i++) {
        for (let j = 0; j < size; j++) {
          const down = (i + j) % 2 === 1;
          const x = j * dx;
          const y = i * dy + (down ? 0.25 : -0.25) * bond;
          if (j === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
          if (down && i < size - 1) {
            ctx.lineTo(x, y + bond);
            ctx.moveTo(x, y);
          }
        }
      }
      ctx.stroke();
    }

    const cell = bond - Math.max(bond * 0.06, 0.5);
    for (let i = 0; i < size; i++) {
      for (let j = 0; j < size; j++) {
        const id = clusterMap[i][j];
        ctx.fillStyle = id < 0 ? grid : spanning.has(id) ? series[1] : colors[id % colors.length];
        const x = (j + (triangular && i % 2 ? 0.5 : 0)) * dx;
        const y = i * dy + (honeycomb ? ((i + j) % 2 ? 0.25 : -0.25) * bond : 0);
        if (lattice === 'square') {
          ctx.fillRect(x - cell / 2, y - cell / 2, cell, cell);
        } else {
          ctx.beginPath();
          ctx.arc(x, y, bond * (honeycomb ? 0.38 : 0.44), 0, 2 * Math.PI);
          ctx.fill();
        }
      }
    }
  });

  return (
    <div ref={containerRef} className="plot aspect-square w-full">
      <canvas
        ref={canvasRef}
        className="block h-full w-full"
        role="img"
        aria-label={`${size} by ${size} ${lattice} lattice. Spanning clusters: ${spanning.size}.`}
      />
    </div>
  );
}

export default function PercolationSim() {
  const [p, setP] = useState(0.59);
  const [size, setSize] = useState(30);
  const [seed, setSeed] = useState(42);
  const [lattice, setLattice] = useState<LatticeType>('square');
  const { z, pc } = lattices[lattice];
  const grid = useMemo(() => generateGrid(size, seed), [size, seed]);
  const clusters = useMemo(() => findClusters(grid, p, lattice), [grid, p, lattice]);
  const counts = useMemo(
    () => probabilities.map((probability) => findClusters(grid, probability, lattice).numClusters),
    [grid, lattice]
  );

  return (
    <SimulationPanel
      title="Site percolation"
      caption="Gray sites are vacant. Orange marks every cluster that connects the top row to the bottom row."
    >
      <SimulationSettings role="group" aria-label="Lattice geometry">
        <SimulationToggle
          options={options}
          value={lattice}
          onChange={(v) => setLattice(v as LatticeType)}
        />
        <span className="font-mono text-xs text-[var(--text-muted)]">
          Neighbors per interior site · z = {z}
        </span>
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>Occupation probability · p = {p.toFixed(2)}</SimulationLabel>
          <Slider
            aria-label="Occupation probability"
            min={0}
            max={1}
            step={0.01}
            value={[p]}
            onValueChange={([v]) => setP(v)}
          />
        </div>
        <div>
          <SimulationLabel>
            Lattice · {size} × {size}
          </SimulationLabel>
          <Slider
            aria-label="Lattice side length"
            min={10}
            max={60}
            step={5}
            value={[size]}
            onValueChange={([v]) => setSize(v)}
          />
        </div>
        <div>
          <SimulationLabel>Random seed · {seed}</SimulationLabel>
          <Slider
            aria-label="Random seed"
            min={1}
            max={200}
            step={1}
            value={[seed]}
            onValueChange={([v]) => setSeed(v)}
          />
        </div>
      </SimulationConfig>
      <div className="grid items-center gap-4 md:grid-cols-2">
        <SimulationMain scaleMode="contain">
          <GridCanvas lattice={lattice} clusters={clusters} />
        </SimulationMain>
        <SimulationAux>
          <CanvasChart
            data={[
              { x: probabilities, y: counts, mode: 'lines+markers', marker: { size: 4 } },
              {
                x: [p],
                y: [clusters.numClusters],
                mode: 'markers',
                marker: { color: 'var(--accent)', size: 10 },
              },
            ]}
            layout={{
              title: 'Cluster count',
              showlegend: false,
              xaxis: { title: 'Occupation probability p', range: [0, 1] },
              yaxis: { title: 'N(p)' },
              margin: { t: 40, r: 20, b: 50, l: 56 },
              shapes: [
                {
                  type: 'line',
                  x0: pc,
                  x1: pc,
                  y0: 0,
                  y1: 1,
                  yref: 'paper',
                  line: { color: 'var(--accent)', width: 1.5, dash: 'dash' },
                },
              ],
            }}
            style={{ width: '100%', height: 360 }}
          />
        </SimulationAux>
      </div>
      <SimulationResults>
        <div className="flex flex-wrap gap-x-6 gap-y-2 text-[var(--text-muted)]">
          <span>Clusters · {clusters.numClusters}</span>
          <span role="status">Spanning clusters · {clusters.spanning.size}</span>
          <span>
            Infinite lattice (dashed) · p<sub>c</sub> {lattice === 'triangular' ? '=' : '≈'} {pc}
          </span>
        </div>
      </SimulationResults>
    </SimulationPanel>
  );
}
