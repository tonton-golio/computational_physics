'use client';

import { useState, useMemo } from 'react';
import {
  SimulationPanel,
  SimulationConfig,
  SimulationMain,
  SimulationNote,
  SimulationLabel,
  Slider,
  CanvasChart,
  type ChartTrace,
  swatch,
} from '@/components/ui/simulation-standard';
import { computeBarL2Error } from '@/domain/simulation/fem-bar';
import type { SimulationComponentProps } from '@/shared/types/simulation';

export default function FEMConvergence({}: SimulationComponentProps) {
  const [maxElements, setMaxElements] = useState(32);

  const { errorTraces, rate } = useMemo(() => {
    const counts = Array.from({ length: maxElements }, (_, i) => i + 1);
    const errors = counts.map(computeBarL2Error);
    const reference = counts.map((n) => errors[0] / n ** 2);

    // Compare the finest mesh with one two elements coarser (h = 1 / n).
    const last = counts.length - 1;
    const rate =
      Math.log(errors[last - 2] / errors[last]) / Math.log(counts[last] / counts[last - 2]);

    const errorTraces: ChartTrace[] = [
      {
        type: 'scatter',
        mode: 'lines+markers',
        x: counts,
        y: errors,
        name: 'FEM L\u00b2 error',
        line: { color: swatch.blue, width: 2 },
        marker: { color: swatch.blue, size: 4 },
      },
      {
        type: 'scatter',
        mode: 'lines',
        x: counts,
        y: reference,
        name: 'O(h\u00b2) reference',
        line: { color: swatch.red, width: 2, dash: 'dash' },
      },
    ];

    return { errorTraces, rate };
  }, [maxElements]);

  return (
    <SimulationPanel
      title="FEM Convergence: Error vs Number of Elements"
      caption={`The L² error measures the gap between the linear elements and the exact parabola u(x) = x − x²/2. The measured convergence order is ${rate.toFixed(2)}.`}
    >
      <SimulationConfig>
        <div className="max-w-xs">
          <SimulationLabel>Max elements: {maxElements}</SimulationLabel>
          <Slider
            min={4}
            max={64}
            step={1}
            value={[maxElements]}
            onValueChange={([v]) => setMaxElements(v)}
            className="w-full"
          />
        </div>
      </SimulationConfig>
      <SimulationMain>
        <CanvasChart
          data={errorTraces}
          layout={{
            xaxis: { title: { text: 'Number of elements' }, type: 'log' },
            yaxis: { title: { text: 'L\u00b2 error' }, type: 'log' },
          }}
          style={{ width: '100%', height: 400 }}
        />
      </SimulationMain>
      <SimulationNote>
        The dashed line shows the predicted slope of −2. For this quadratic solution, quadratic
        elements would reproduce the exact profile up to roundoff.
      </SimulationNote>
    </SimulationPanel>
  );
}
