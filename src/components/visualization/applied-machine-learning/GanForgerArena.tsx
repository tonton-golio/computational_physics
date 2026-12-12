'use client';

import { useEffect, useMemo, useState } from 'react';
import {
  CanvasChart,
  SimulationButton,
  SimulationCheckbox,
  SimulationConfig,
  SimulationLabel,
  SimulationMain,
  SimulationNote,
  SimulationPanel,
  SimulationPlayButton,
  SimulationReadout,
  SimulationResults,
  SimulationSettings,
  Slider,
  swatch,
  type ChartTrace,
} from '@/components/ui/simulation-standard';
import {
  advanceMixture,
  initialMixture,
  MAX_EPOCH,
  observeMixture,
  targetSamples,
} from '@/domain/simulation/gan-distribution';
import { linspace } from '@/lib/math';
import type { SimulationComponentProps } from '@/shared/types/simulation';

const bins = linspace(-5, 6, 50);
const binWidth = bins[1] - bins[0];

function histogram(samples: number[]) {
  const counts = new Array<number>(bins.length).fill(0);
  for (const sample of samples) {
    const index = Math.floor((sample - bins[0]) / binWidth + 0.5);
    if (index >= 0 && index < counts.length) counts[index]++;
  }
  return counts.map((count) => count / (samples.length * binWidth));
}

const targetDensity = histogram(targetSamples);

export default function GanForgerArena({}: SimulationComponentProps) {
  const [state, setState] = useState(initialMixture);
  const [playing, setPlaying] = useState(false);
  const [collapse, setCollapse] = useState(false);
  const [showDistance, setShowDistance] = useState(true);
  const [speed, setSpeed] = useState(50);

  const epoch = state.history.length;
  const done = epoch >= MAX_EPOCH;
  const running = playing && !done;

  useEffect(() => {
    if (!running) return;
    const interval = setInterval(
      () => {
        setState((prev) => advanceMixture(prev, collapse, 1));
      },
      Math.max(10, 200 - speed * 2)
    );
    return () => clearInterval(interval);
  }, [running, speed, collapse]);

  const { samples, metrics } = useMemo(() => observeMixture(state, collapse), [state, collapse]);
  const history = [...state.history, metrics];
  const epochs = history.map((_, i) => i);
  const mode = epoch === 0 ? 'markers' : 'lines';
  const traces: ChartTrace[] = [
    {
      x: epochs,
      y: history.map((m) => m.diversity),
      mode,
      marker: { size: 9 },
      line: { color: swatch.blue },
      name: 'Diversity',
    },
  ];
  if (showDistance) {
    traces.push({
      x: epochs,
      y: history.map((m) => m.wasserstein),
      mode,
      marker: { size: 9 },
      line: { color: swatch.red, dash: 'dash' },
      name: 'Wasserstein distance',
    });
  }

  return (
    <SimulationPanel
      title="GAN distribution matching"
      caption="Three Gaussian peaks move toward known targets. Force a collapse to see what happens when the generator samples only the first peak."
    >
      <SimulationSettings>
        <div className="flex flex-wrap gap-2">
          <SimulationButton
            variant="primary"
            onClick={() => setState((prev) => advanceMixture(prev, collapse, 5))}
            disabled={running || done}
          >
            Train 5 steps
          </SimulationButton>
          <SimulationPlayButton
            isRunning={running}
            onToggle={() => setPlaying((value) => !value)}
            labels={{ play: 'Full Training', pause: 'Pause' }}
            disabled={done}
          />
          <SimulationButton
            onClick={() => {
              setPlaying(false);
              setState(initialMixture());
            }}
          >
            Reset
          </SimulationButton>
        </div>
        <SimulationCheckbox
          checked={showDistance}
          onChange={setShowDistance}
          label="Show Wasserstein distance"
        />
        <SimulationCheckbox checked={collapse} onChange={setCollapse} label="Force mode collapse" />
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>Speed: {speed}</SimulationLabel>
          <Slider
            min={10}
            max={100}
            step={5}
            value={[speed]}
            onValueChange={([v]) => setSpeed(v)}
          />
        </div>
      </SimulationConfig>
      <SimulationMain>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <CanvasChart
            data={[
              {
                x: bins,
                y: targetDensity,
                mode: 'lines',
                name: 'Target',
                line: { color: swatch.blue },
              },
              {
                x: bins,
                y: histogram(samples),
                mode: 'lines',
                name: 'Generator',
                line: { color: swatch.red, dash: 'dash' },
              },
            ]}
            layout={{ xaxis: { title: 'Value' }, yaxis: { title: 'Density' } }}
            style={{ width: '100%', height: 320 }}
          />
          <CanvasChart
            data={traces}
            layout={{
              xaxis: { title: 'Epoch', range: [-0.25, Math.max(5, epoch)] },
              yaxis: { title: 'Mean distance' },
            }}
            style={{ width: '100%', height: 320 }}
          />
        </div>
      </SimulationMain>
      <SimulationResults>
        <SimulationReadout>
          Epoch · {epoch}/{MAX_EPOCH}
        </SimulationReadout>
        <SimulationReadout>Diversity · {metrics.diversity.toFixed(2)}</SimulationReadout>
        {showDistance && (
          <SimulationReadout>
            Wasserstein distance · {metrics.wasserstein.toFixed(2)}
          </SimulationReadout>
        )}
      </SimulationResults>
      <SimulationNote>
        Diversity averages the distance between pairs of generated values. The Wasserstein distance
        averages the gap between sorted target and generated samples. Both measure the current
        samples. The model uses a fixed update rule to illustrate coverage.
      </SimulationNote>
    </SimulationPanel>
  );
}
