"use client";

import { runMDPSimulation } from '@/domain/simulation/mdp-simulation';
import { useEffect, useState } from 'react';
import {
  SimulationPanel,
  SimulationConfig,
  SimulationMain,
  SimulationNote,
  SimulationLabel,
  Slider,
  CanvasChart,
  swatch,
  tint,
} from '@/components/ui/simulation-standard';
import {
  runMDPSimulationWorker,
  type MDPSimulationResult,
} from '@/features/simulation/simulation-worker.client';
import type { SimulationComponentProps } from '@/shared/types/simulation';

export default function MDPSimulation({}: SimulationComponentProps) {
  const [costPerUnfilled, setCostPerUnfilled] = useState(0.1);
  const [setupCost, setSetupCost] = useState(0.5);
  const [maxUnfilled, setMaxUnfilled] = useState(10);
  const [alpha, setAlpha] = useState(0.5);
  const [timeHorizon, setTimeHorizon] = useState(300);
  const [plotData, setPlotData] = useState<MDPSimulationResult | null>(null);

  useEffect(() => {
    let active = true;
    const timeout = window.setTimeout(() => {
      const params = {
        costPerUnfilled,
        setupCost,
        maxUnfilled,
        alpha,
        timeHorizon,
      };
      void runMDPSimulationWorker(params)
        .then((result) => {
          if (!active) return;
          setPlotData(result);
        })
        .catch(() => {
          if (!active) return;
          setPlotData(runMDPSimulation(params));
        });
    }, 80);

    return () => {
      active = false;
      window.clearTimeout(timeout);
    };
  }, [costPerUnfilled, setupCost, maxUnfilled, alpha, timeHorizon]);

  return (
    <SimulationPanel title="MDP Example: Order Processing Cost" caption="Orders arrive with probability &alpha;. We can process all unfilled orders (paying setup cost K) or wait (paying holding cost c per unfilled order per period). The maximum backlog is n. Explore how the fill probability affects total cost.">
      <SimulationConfig>
        <div>
          <SimulationLabel>
            Cost/unfilled (c): {costPerUnfilled.toFixed(2)}
          </SimulationLabel>
          <Slider
            min={0.01}
            max={1.0}
            step={0.01}
            value={[costPerUnfilled]}
            onValueChange={([v]) => setCostPerUnfilled(v)}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>
            Setup cost (K): {setupCost.toFixed(2)}
          </SimulationLabel>
          <Slider
            min={0.1}
            max={5.0}
            step={0.1}
            value={[setupCost]}
            onValueChange={([v]) => setSetupCost(v)}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>
            Max unfilled (n): {maxUnfilled}
          </SimulationLabel>
          <Slider
            min={1}
            max={50}
            step={1}
            value={[maxUnfilled]}
            onValueChange={([v]) => setMaxUnfilled(v)}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>
            Order prob (&alpha;): {alpha.toFixed(2)}
          </SimulationLabel>
          <Slider
            min={0.1}
            max={1.0}
            step={0.05}
            value={[alpha]}
            onValueChange={([v]) => setAlpha(v)}
            className="w-full"
          />
        </div>
        <div>
          <SimulationLabel>
            Horizon (T): {timeHorizon}
          </SimulationLabel>
          <Slider
            min={50}
            max={1000}
            step={50}
            value={[timeHorizon]}
            onValueChange={([v]) => setTimeHorizon(v)}
            className="w-full"
          />
        </div>
      </SimulationConfig>

      <SimulationMain>
      {!plotData ? (
        <div className="flex h-[420px] items-center justify-center rounded border border-[var(--border-strong)] bg-[var(--surface-2)] text-sm text-[var(--text-muted)]">
          Running simulation...
        </div>
      ) : (
        <CanvasChart
          data={[
            {
              x: plotData.probFills,
              y: plotData.avgCosts,
              type: 'scatter',
              mode: 'lines+markers',
              name: 'Average cost',
              line: { color: swatch.blue, width: 2 },
              marker: { size: 5 },
            },
            {
              x: plotData.probFills.concat([...plotData.probFills].reverse()),
              y: plotData.minCosts.concat([...plotData.maxCosts].reverse()),
              type: 'scatter',
              fill: 'toself',
              fillcolor: tint(swatch.blue, 0.15),
              line: { color: 'transparent' },
              name: 'Min-Max range',
              showlegend: true,
            },
            {
              x: [plotData.probFills[plotData.optIdx]],
              y: [plotData.avgCosts[plotData.optIdx]],
              type: 'scatter',
              mode: 'markers',
              name: `Optimal p*=${plotData.probFills[plotData.optIdx].toFixed(3)}`,
              marker: { size: 12, color: swatch.green, symbol: 'star' },
            },
          ]}
          layout={{
            title: { text: 'Total Cost vs Fill Probability' },
            xaxis: {
              title: { text: 'Probability of processing orders' },
            },
            yaxis: { title: { text: 'Total cost' } },
            height: 420,
            legend: { x: 0.6, y: 1 },
            margin: { t: 40, b: 60, l: 60, r: 20 },
          }}
          style={{ width: '100%' }}
        />
      )}
      </SimulationMain>

      <SimulationNote>
        <p>
          Too low a fill probability accumulates holding costs; too high triggers frequent setup costs.
          The optimal policy balances these two competing costs.
        </p>
      </SimulationNote>
    </SimulationPanel>
  );
}
