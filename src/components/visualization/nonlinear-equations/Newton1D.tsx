import React, { useState, useMemo } from 'react';
import { Slider } from '@/components/ui/slider';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { SimulationPanel, SimulationSettings, SimulationConfig, SimulationResults, SimulationLabel, SimulationButton } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';

interface Func {
  name: string;
  f: (x: number) => number;
  df: (x: number) => number;
}

const functions: Func[] = [
  {
    name: 'sin(x)',
    f: (x) => Math.sin(x),
    df: (x) => Math.cos(x),
  },
  {
    name: 'x² - 2',
    f: (x) => x * x - 2,
    df: (x) => 2 * x,
  },
  {
    name: 'eˣ - 2',
    f: (x) => Math.exp(x) - 2,
    df: (x) => Math.exp(x),
  },
  {
    name: '1/(x-3) + 1',
    f: (x) => 1 / (x - 3) + 1,
    df: (x) => -1 / ((x - 3) ** 2),
  },
];

const Newton1D: React.FC<SimulationComponentProps> = () => {
  const [selectedFunc, setSelectedFunc] = useState(0);
  const [x0, setX0] = useState(1.0);
  const [maxSteps, setMaxSteps] = useState(10);
  const [currentStep, setCurrentStep] = useState(0);

  const f = functions[selectedFunc].f;
  const df = functions[selectedFunc].df;

  const path = useMemo(() => {
    const path: number[] = [x0];
    let x = x0;
    for (let i = 0; i < maxSteps; i++) {
      const fx = f(x);
      if (Math.abs(fx) < 1e-8) break;
      const dfx = df(x);
      if (!Number.isFinite(fx) || !Number.isFinite(dfx) || Math.abs(dfx) < 1e-12) break;
      x -= fx / dfx;
      if (!Number.isFinite(x) || !Number.isFinite(f(x))) break;
      path.push(x);
    }
    return path;
  }, [f, df, x0, maxSteps]);

  const data = useMemo(() => {
    const xRange = [-5, 5];
    const xGrid = Array.from({length: 1000}, (_, i) => xRange[0] + i * (xRange[1] - xRange[0]) / 999);
    // Leave a gap at the pole instead of connecting its two branches.
    const yGrid = xGrid.map(x => selectedFunc === 3 && Math.abs(x - 3) < 0.05 ? NaN : f(x));
    const traces: any[] = [
      {
        x: xGrid,
        y: yGrid,
        type: 'scatter' as const,
        mode: 'lines' as const,
        name: 'f(x)',
        line: {color: '#3b82f6'},
      },
      {
        x: xRange,
        y: [0, 0],
        mode: 'lines',
        line: {color: 'var(--text-muted)', dash: 'dash'},
        showlegend: false,
      },
    ];

    // Rise to the graph, then follow its tangent to the next intercept.
    for (let i = 0; i < Math.min(currentStep, path.length - 1); i++) {
      const xi = path[i];
      traces.push({
        x: [xi, xi, path[i + 1]],
        y: [0, f(xi), 0],
        mode: 'lines',
        line: {color: 'var(--accent)', width: 2},
        showlegend: false,
      });
    }

    // Current point
    if (path.length > 0) {
      traces.push({
        x: [path[0]],
        y: [0],
        type: 'scatter' as const,
        mode: 'markers' as const,
        marker: {color: 'green', size: 12},
        name: 'Start',
      });
    }
    if (currentStep < path.length) {
      traces.push({
        x: [path[currentStep]],
        y: [0],
        type: 'scatter' as const,
        mode: 'markers' as const,
        marker: {color: 'orange', size: 10},
        name: 'Current',
      });
    }

    return traces;
  }, [f, path, currentStep, selectedFunc]);

  const layout = {
    title: { text: `${functions[selectedFunc].name} - Newton tangents` },
    xaxis: {title: { text: 'x' }},
    yaxis: {title: { text: 'y' }},
  };

  const handleStep = () => {
    setCurrentStep((prev) => Math.min(prev + 1, path.length - 1));
  };

  const handleReset = () => {
    setCurrentStep(0);
  };

  React.useEffect(() => {
    setCurrentStep(0);
  }, [x0, selectedFunc, maxSteps]);

  return (
    <SimulationPanel title="Newton's Method (1D)">
      <SimulationSettings>
        <div>
          <SimulationLabel>Function:</SimulationLabel>
          <select aria-label="Function" value={selectedFunc} onChange={(e) => setSelectedFunc(Number(e.target.value))} className="ml-2">
            {functions.map((func, idx) => (
              <option key={idx} value={idx}>{func.name}</option>
            ))}
          </select>
        </div>
        <div>
          <SimulationButton variant="primary" onClick={handleStep}>Step</SimulationButton>
          <SimulationButton onClick={handleReset}>Reset</SimulationButton>
        </div>
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>x₀: {x0.toFixed(2)}</SimulationLabel>
          <Slider
            min={-5}
            max={5}
            step={0.1}
            value={[x0]}
            onValueChange={([v]) => setX0(v)}
            className="ml-2"
          />
        </div>
        <div>
          <SimulationLabel>Max Steps: {maxSteps}</SimulationLabel>
          <Slider
            min={5}
            max={20}
            value={[maxSteps]}
            onValueChange={([v]) => setMaxSteps(v)}
            className="ml-2"
          />
        </div>
      </SimulationConfig>
      <SimulationMain>
        <CanvasChart data={data} layout={layout} style={{ width: '100%', height: 600 }} />
      </SimulationMain>
      <SimulationResults>
        <div>Path length: {path.length}, Current step: {currentStep}, Last estimate: {path[path.length-1]?.toPrecision(6)}
          {Math.abs(f(path[path.length - 1])) >= 1e-8 && ' · No convergence'}
          {!Number.isFinite(f(x0)) && ' · Function undefined at the starting point'}</div>
      </SimulationResults>
    </SimulationPanel>
  );
};

export default Newton1D;
