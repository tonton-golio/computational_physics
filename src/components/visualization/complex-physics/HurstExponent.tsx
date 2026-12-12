"use client";

import { useState, useMemo } from 'react';
import { CanvasChart } from '@/components/ui/canvas-chart';
import { Slider } from '@/components/ui/slider';
import { SimulationPanel, SimulationSettings, SimulationConfig, SimulationLabel, SimulationButton } from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import type { SimulationComponentProps } from '@/shared/types/simulation';

function generateBrownianTimeSeries(length: number, drift: number, volatility: number): number[] {
  const series: number[] = [100]; // starting price
  for (let i = 1; i < length; i++) {
    const dt = 1;
    // Box-Muller: unit-variance standard-normal increment
    const u1 = Math.random();
    const u2 = Math.random();
    const dW = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * Math.sqrt(dt);
    series.push(series[i - 1] * Math.exp((drift - 0.5 * volatility * volatility) * dt + volatility * dW));
  }
  return series;
}

function computeHurstExponent(timeSeries: number[], maxLag: number): number {
  const lags = Array.from({ length: maxLag - 1 }, (_, i) => i + 2);
  const logLags: number[] = [];
  const logTau: number[] = [];

  for (const lag of lags) {
    const diffs: number[] = [];
    for (let i = lag; i < timeSeries.length; i++) {
      diffs.push(timeSeries[i] - timeSeries[i - lag]);
    }
    if (diffs.length === 0) continue;

    const mean = diffs.reduce((s, v) => s + v, 0) / diffs.length;
    const variance = diffs.reduce((s, v) => s + (v - mean) ** 2, 0) / diffs.length;
    const std = Math.sqrt(variance);

    if (std > 0) {
      logLags.push(Math.log(lag));
      logTau.push(Math.log(std));
    }
  }

  // Linear regression in log-log space
  if (logLags.length < 2) return 0.5;
  const n = logLags.length;
  const sumX = logLags.reduce((s, v) => s + v, 0);
  const sumY = logTau.reduce((s, v) => s + v, 0);
  const sumXY = logLags.reduce((s, v, i) => s + v * logTau[i], 0);
  const sumX2 = logLags.reduce((s, v) => s + v * v, 0);

  const slope = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
  return slope;
}

function computeVarianceVsLag(timeSeries: number[]): { lags: number[]; vars: number[] } {
  const lags: number[] = [];
  const vars: number[] = [];

  for (let lag = 1; lag <= Math.min(30, Math.floor(timeSeries.length / 4)); lag++) {
    const diffs: number[] = [];
    for (let i = lag; i < timeSeries.length; i++) {
      diffs.push(timeSeries[i] - timeSeries[i - lag]);
    }
    if (diffs.length > 0) {
      lags.push(lag);
      const mean = diffs.reduce((s, v) => s + v, 0) / diffs.length;
      vars.push(diffs.reduce((s, v) => s + (v - mean) ** 2, 0) / diffs.length);
    }
  }

  return { lags, vars };
}

export default function HurstExponent({}: SimulationComponentProps) {
  const [seriesLength, setSeriesLength] = useState(500);
  const [drift, setDrift] = useState(0.0005);
  const [volatility, setVolatility] = useState(0.02);
  const [seed, setSeed] = useState(0);

  const { timeSeries, hurstValues, varData } = useMemo(() => {
    const ts = generateBrownianTimeSeries(seriesLength, drift, volatility);

    // Compute Hurst at various max lags
    const logPrice = ts.map(Math.log);
    const lagValues = Array.from(
      { length: 10 },
      (_, i) => Math.floor(5 + (i * (seriesLength - 5)) / 10)
    );
    const hurstValues = lagValues.map(lag => ({
      lag,
      H: computeHurstExponent(logPrice, lag),
    }));

    const varData = computeVarianceVsLag(logPrice);

    return { timeSeries: ts, hurstValues, varData };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [seriesLength, drift, volatility, seed]);

  return (
    <SimulationPanel title="Hurst Exponent">
      <SimulationSettings>
        <SimulationButton variant="primary" onClick={() => setSeed(s => s + 1)}>
          Resample
        </SimulationButton>
      </SimulationSettings>
      <SimulationConfig>
        <div>
          <SimulationLabel>Series Length: {seriesLength}</SimulationLabel>
          <Slider
            min={100}
            max={2000}
            step={50}
            value={[seriesLength]}
            onValueChange={([v]) => setSeriesLength(v)}
            className="w-48"
          />
        </div>
        <div>
          <SimulationLabel>Drift: {drift.toFixed(4)}</SimulationLabel>
          <Slider
            min={-0.005}
            max={0.005}
            step={0.0001}
            value={[drift]}
            onValueChange={([v]) => setDrift(v)}
            className="w-48"
          />
        </div>
        <div>
          <SimulationLabel>Volatility: {volatility.toFixed(3)}</SimulationLabel>
          <Slider
            min={0.001}
            max={0.1}
            step={0.001}
            value={[volatility]}
            onValueChange={([v]) => setVolatility(v)}
            className="w-48"
          />
        </div>
      </SimulationConfig>

      <SimulationMain>
        {/* Time series and variance */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <CanvasChart
          data={[{
            y: timeSeries,
            type: 'scatter',
            mode: 'lines',
            line: { color: '#3b82f6', width: 1.5 },
          }]}
          layout={{
            title: { text: 'Simulated Price Series (GBM)', font: { size: 13 } },
            xaxis: { title: { text: 'Time' } },
            yaxis: { title: { text: 'Price' } },
            margin: { t: 40, r: 20, b: 50, l: 60 },
          }}
          style={{ width: '100%', height: 300 }}
        />
        <CanvasChart
          data={[
            {
              x: varData.lags,
              y: varData.vars,
              type: 'scatter',
              mode: 'markers',
              marker: { color: '#10b981', size: 6 },
              name: 'Data',
            },
          ]}
          layout={{
            title: { text: 'Variance vs Lag', font: { size: 13 } },
            xaxis: { title: { text: 'Lag τ (steps)' } },
            yaxis: { title: { text: 'Var[Δ log price]' } },
            margin: { t: 40, r: 20, b: 50, l: 60 },
          }}
          style={{ width: '100%', height: 300 }}
        />
      </div>

      {/* Hurst exponent */}
      <CanvasChart
        data={[
          {
            x: hurstValues.map(h => h.lag),
            y: hurstValues.map(h => h.H),
            type: 'scatter',
            mode: 'markers',
            marker: { color: '#f59e0b', size: 8 },
            name: 'H',
          },
          {
            x: [hurstValues[0]?.lag ?? 0, hurstValues[hurstValues.length - 1]?.lag ?? 1],
            y: [0.5, 0.5],
            type: 'scatter',
            mode: 'lines',
            line: { color: '#ef4444', width: 1, dash: 'dash' },
            name: 'H = 0.5 (Brownian)',
          },
        ]}
        layout={{
          title: { text: 'Hurst Exponent at Various Max Lags', font: { size: 14 } },
          xaxis: { title: { text: 'Max Lag' } },
          yaxis: { title: { text: 'Hurst Exponent H' } },
          showlegend: true,
          margin: { t: 40, r: 20, b: 50, l: 60 },
        }}
        style={{ width: '100%', height: 300 }}
      />
      </SimulationMain>
    </SimulationPanel>
  );
}
