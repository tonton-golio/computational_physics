'use client';

import { useMemo, useState } from 'react';
import {
  type Aggregation,
  passMessages,
  meanPairDistance,
} from '@/domain/simulation/graph-learning';
import {
  SimulationPanel,
  SimulationSvg,
  SimulationReadout,
  SimulationSettings,
  SimulationMain,
  SimulationResults,
  SimulationLabel,
  SimulationButton,
  swatch,
  tint,
} from '@/components/ui/simulation-standard';
import { dataPixel, contrastingInk } from '@/lib/canvas-theme';
import type { SimulationComponentProps } from '@/shared/types/simulation';

interface GnnNode {
  id: string;
  x: number;
  y: number;
}

interface GnnEdge {
  source: string;
  target: string;
}

// Preset graphs
const PRESET_GRAPHS: Record<string, { nodes: GnnNode[]; edges: GnnEdge[] }> = {
  'Small graph': {
    nodes: [
      { id: 'A', x: 150, y: 80 },
      { id: 'B', x: 350, y: 60 },
      { id: 'C', x: 480, y: 180 },
      { id: 'D', x: 400, y: 340 },
      { id: 'E', x: 180, y: 300 },
      { id: 'F', x: 50, y: 190 },
    ],
    edges: [
      { source: 'A', target: 'B' },
      { source: 'A', target: 'F' },
      { source: 'B', target: 'C' },
      { source: 'C', target: 'D' },
      { source: 'D', target: 'E' },
      { source: 'E', target: 'F' },
      { source: 'A', target: 'E' },
      { source: 'B', target: 'D' },
    ],
  },
  'Star graph': {
    nodes: [
      { id: 'Center', x: 280, y: 200 },
      { id: 'A', x: 280, y: 50 },
      { id: 'B', x: 430, y: 120 },
      { id: 'C', x: 430, y: 280 },
      { id: 'D', x: 280, y: 350 },
      { id: 'E', x: 130, y: 280 },
      { id: 'F', x: 130, y: 120 },
    ],
    edges: [
      { source: 'Center', target: 'A' },
      { source: 'Center', target: 'B' },
      { source: 'Center', target: 'C' },
      { source: 'Center', target: 'D' },
      { source: 'Center', target: 'E' },
      { source: 'Center', target: 'F' },
    ],
  },
  Molecular: {
    nodes: [
      { id: 'C1', x: 200, y: 100 },
      { id: 'C2', x: 350, y: 100 },
      { id: 'C3', x: 425, y: 230 },
      { id: 'C4', x: 350, y: 350 },
      { id: 'C5', x: 200, y: 350 },
      { id: 'C6', x: 125, y: 230 },
      { id: 'O', x: 500, y: 100 },
      { id: 'N', x: 50, y: 100 },
    ],
    edges: [
      { source: 'C1', target: 'C2' },
      { source: 'C2', target: 'C3' },
      { source: 'C3', target: 'C4' },
      { source: 'C4', target: 'C5' },
      { source: 'C5', target: 'C6' },
      { source: 'C6', target: 'C1' },
      { source: 'C2', target: 'O' },
      { source: 'C6', target: 'N' },
    ],
  },
};

function initialEmbedding(nodeId: string, idx: number): number[] {
  // Unique initial embedding per node using simple hash
  const h = nodeId.charCodeAt(0) * 31 + idx * 7;
  return [
    Math.sin(h * 0.1) * 0.5 + 0.5,
    Math.cos(h * 0.3) * 0.5 + 0.5,
    Math.sin(h * 0.7 + 1) * 0.5 + 0.5,
  ];
}

function embeddingColors(emb: number[]) {
  const r = Math.round(emb[0] * 200 + 55);
  const g = Math.round(emb[1] * 200 + 55);
  const b = Math.round(emb[2] * 200 + 55);
  return { fill: dataPixel(r, g, b), ink: contrastingInk(r, g, b) };
}

function formatEmbedding(values: number[]) {
  return '[' + values.map((value) => value.toFixed(3)).join(', ') + ']';
}

export default function GnnMessagePassingLive({}: SimulationComponentProps) {
  const [preset, setPreset] = useState('Small graph');
  const [layers, setLayers] = useState<Aggregation[]>([]);
  const [aggregation, setAggregation] = useState<Aggregation>('mean');
  const [selected, setSelected] = useState('');
  const { nodes, edges } = PRESET_GRAPHS[preset];

  const { links, neighbors, initial } = useMemo(() => {
    const indices = new Map(nodes.map((node, i) => [node.id, i]));
    const links = edges.map(({ source, target }) => [indices.get(source)!, indices.get(target)!]);
    const neighbors = nodes.map(() => [] as number[]);
    for (const [a, b] of links) {
      neighbors[a].push(b);
      neighbors[b].push(a);
    }
    return { links, neighbors, initial: nodes.map((node, i) => initialEmbedding(node.id, i)) };
  }, [nodes, edges]);

  // Replay up to eight choices. Switching the menu only affects the next layer.
  const { current, previous } = useMemo(() => {
    let current = initial;
    let previous = initial;
    for (const rule of layers) {
      previous = current;
      current = passMessages(previous, neighbors, rule);
    }
    return { current, previous };
  }, [initial, neighbors, layers]);

  const selectedIndex = nodes.findIndex((node) => node.id === selected);
  const lastRule = layers.at(-1);
  function reset() {
    setLayers([]);
    setSelected('');
  }

  return (
    <SimulationPanel
      title="Graph message passing"
      caption="Choose a node to inspect its neighbors. Each step averages its old vector with the combined message, then clips each component to the interval [0, 1]."
    >
      <SimulationSettings>
        <SimulationLabel>
          Preset
          <select
            className="mt-1 block"
            aria-label="Preset"
            value={preset}
            onChange={(e) => {
              setPreset(e.target.value);
              reset();
            }}
          >
            {Object.keys(PRESET_GRAPHS).map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </SimulationLabel>
        <SimulationLabel>
          Aggregation
          <select
            className="mt-1 block"
            aria-label="Aggregation"
            value={aggregation}
            onChange={(e) => setAggregation(e.target.value as Aggregation)}
          >
            <option value="mean">Mean</option>
            <option value="sum">Sum</option>
            <option value="max">Max</option>
          </select>
        </SimulationLabel>
        <SimulationLabel>
          Inspect node
          <select
            className="mt-1 block"
            aria-label="Inspect node"
            value={selected}
            onChange={(e) => setSelected(e.target.value)}
          >
            <option value="">All nodes</option>
            {nodes.map((node) => (
              <option key={node.id}>{node.id}</option>
            ))}
          </select>
        </SimulationLabel>
        <SimulationButton
          variant="primary"
          onClick={() => setLayers((prev) => [...prev, aggregation])}
          disabled={layers.length >= 8}
        >
          {layers.length >= 8 ? 'All layers applied' : 'Step (Layer ' + (layers.length + 1) + ')'}
        </SimulationButton>
        <SimulationButton onClick={reset}>Reset</SimulationButton>
      </SimulationSettings>
      <SimulationMain scaleMode="contain">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 items-center">
          <SimulationSvg
            label="Node embeddings and connections. Select a node to highlight incoming messages."
            viewBox="0 0 550 400"
            maxWidth={550}
          >
            {links.map(([a, b]) => {
              const active = a === selectedIndex || b === selectedIndex;
              const from = nodes[a === selectedIndex ? b : a];
              const to = nodes[a === selectedIndex ? a : b];
              const angle = (Math.atan2(to.y - from.y, to.x - from.x) * 180) / Math.PI;
              return (
                <g key={a + '-' + b}>
                  <line
                    x1={from.x}
                    y1={from.y}
                    x2={to.x}
                    y2={to.y}
                    stroke={active ? swatch.amber : tint(swatch.gray, 0.65)}
                    strokeWidth={active ? 4 : 2}
                  />
                  {active && (
                    <path
                      d="M-9 -7 L9 0 L-9 7 Z"
                      fill={swatch.amber}
                      transform={
                        'translate(' +
                        (from.x + to.x) / 2 +
                        ' ' +
                        (from.y + to.y) / 2 +
                        ') rotate(' +
                        angle +
                        ')'
                      }
                    />
                  )}
                </g>
              );
            })}
            {nodes.map(({ id, x, y }, i) => {
              const { fill, ink } = embeddingColors(current[i]);
              return (
                <g
                  key={id}
                  onClick={() => setSelected(id === selected ? '' : id)}
                  className="cursor-pointer"
                >
                  {i === selectedIndex && (
                    <circle
                      cx={x}
                      cy={y}
                      r={39}
                      stroke={swatch.amber}
                      strokeWidth={4}
                      fill="none"
                    />
                  )}
                  <circle cx={x} cy={y} r={32} fill={fill} stroke={swatch.ink} strokeWidth={1} />
                  <text
                    x={x}
                    y={y}
                    textAnchor="middle"
                    dominantBaseline="central"
                    fill={ink}
                    fontSize={id.length > 2 ? 15 : 21}
                    fontWeight={600}
                  >
                    {id}
                  </text>
                </g>
              );
            })}
          </SimulationSvg>
          <SimulationReadout>
            <p className="mb-2">Current embeddings · Layer {layers.length}/8</p>
            {nodes.map(({ id }, i) => (
              <div key={id} className="flex flex-wrap justify-between py-1">
                <span>{id}</span>
                <span>{formatEmbedding(current[i])}</span>
              </div>
            ))}
          </SimulationReadout>
        </div>
      </SimulationMain>
      <SimulationResults>
        {selectedIndex >= 0 && (
          <SimulationReadout>
            <p>
              Node {selected} · Neighbors{' '}
              {neighbors[selectedIndex].map((i) => nodes[i].id).join(', ')}
            </p>
            {lastRule && (
              <>
                <p>Before step · {formatEmbedding(previous[selectedIndex])}</p>
                <p>Messages received ({lastRule})</p>
                {neighbors[selectedIndex].map((i) => (
                  <p key={i}>
                    {nodes[i].id} · {formatEmbedding(previous[i])}
                  </p>
                ))}
                <p>After step · {formatEmbedding(current[selectedIndex])}</p>
              </>
            )}
          </SimulationReadout>
        )}
        <SimulationReadout>
          Mean distance between node vectors · {meanPairDistance(current).toFixed(3)} (initial{' '}
          {meanPairDistance(initial).toFixed(3)})
        </SimulationReadout>
      </SimulationResults>
    </SimulationPanel>
  );
}
