'use client';

import { useEffect, useMemo, useState, useCallback } from 'react';
import {
  SimulationPanel,
  SimulationSettings,
  SimulationMain,
  SimulationButton,
  SimulationPlayButton,
  CanvasHeatmap,
  swatch,
} from '@/components/ui/simulation-standard';
import { qrStep } from '@/domain/simulation/scientific-computing';
import type { SimulationComponentProps } from '@/shared/types/simulation';

function buildQRChartState(A: number[][], iter: number) {
  const z = A.map((row) => row.slice());

  const data = [
    {
      z,
      colorscale: 'RdBu',
      showscale: true,
      x: ['Col 1', 'Col 2', 'Col 3'],
      y: ['Row 1', 'Row 2', 'Row 3'],
    },
  ];

  const layout = {
    title: { text: `QR Algorithm \u2014 Iteration ${iter}` },
    annotations: A.flatMap((row, i) =>
      row.map((val, j) => ({
        x: j,
        y: i,
        text: val.toFixed(2),
        font: { color: swatch.ink },
        showarrow: false,
      }))
    ),
  };

  return { data, layout };
}

const INITIAL_STATE = {
  matrix: [
    [4, 1, 2],
    [2, 3, 1],
    [1, 2, 2],
  ],
  iteration: 0,
};

export default function QRAlgorithmAnimation({}: SimulationComponentProps) {
  const [{ matrix, iteration }, setState] = useState(INITIAL_STATE);
  const [isRunning, setIsRunning] = useState(false);
  const chartState = useMemo(() => buildQRChartState(matrix, iteration), [matrix, iteration]);

  const step = useCallback(() => {
    setState((state) => ({ matrix: qrStep(state.matrix), iteration: state.iteration + 1 }));
  }, []);

  const reset = () => {
    setIsRunning(false);
    setState(INITIAL_STATE);
  };

  useEffect(() => {
    if (!isRunning) return;
    const interval = setInterval(step, 1000);
    return () => clearInterval(interval);
  }, [isRunning, step]);

  return (
    <SimulationPanel
      title="QR Algorithm"
      caption="Factor A = QR, then form A' = RQ. Each step preserves the eigenvalues. In real arithmetic a complex conjugate pair can persist in a 2 × 2 block."
    >
      <SimulationSettings>
        <div className="flex gap-4 items-center">
          <SimulationPlayButton isRunning={isRunning} onToggle={() => setIsRunning(!isRunning)} />
          <SimulationButton variant="primary" onClick={step} disabled={isRunning}>
            Step
          </SimulationButton>
          <SimulationButton variant="secondary" onClick={reset}>
            Reset
          </SimulationButton>
        </div>
      </SimulationSettings>
      <SimulationMain>
        <CanvasHeatmap
          data={chartState.data}
          layout={chartState.layout}
          style={{ width: '100%', height: 320 }}
        />
      </SimulationMain>
    </SimulationPanel>
  );
}
