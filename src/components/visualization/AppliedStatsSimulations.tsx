'use client';

import React, { useState, useMemo } from 'react';
import { CanvasChart } from '@/components/ui/canvas-chart';
import RegressionAnalysis from './applied-statistics/RegressionAnalysis';
import DataExploration from './applied-statistics/DataExploration';
import BayesianInference from './applied-statistics/BayesianInference';
import ConfidenceIntervals from './applied-statistics/ConfidenceIntervals';
import CorrelationAnalysis from './applied-statistics/CorrelationAnalysis';
import BootstrapResampling from './applied-statistics/BootstrapResampling';
import WhichAverage from './applied-statistics/WhichAverage';
import WeightedMean from './applied-statistics/WeightedMean';
import LikelihoodSurface from './applied-statistics/LikelihoodSurface';
import PoissonToGaussian from './applied-statistics/PoissonToGaussian';
import AcceptReject from './applied-statistics/AcceptReject';
import MonteCarloIntegrationStats from './applied-statistics/MonteCarloIntegrationStats';
import ResidualPattern from './applied-statistics/ResidualPattern';
import VarianceDecomposition from './applied-statistics/VarianceDecomposition';
import InteractionSurface from './applied-statistics/InteractionSurface';
import RandomizationVsBlocking from './applied-statistics/RandomizationVsBlocking';
import ShrinkagePlot from './applied-statistics/ShrinkagePlot';
import SpaghettiTrajectory from './applied-statistics/SpaghettiTrajectory';
import MissingnessMechanisms from './applied-statistics/MissingnessMechanisms';
import PriorInfluence from './applied-statistics/PriorInfluence';
import ProfileLikelihood from './applied-statistics/ProfileLikelihood';
import OverfittingCarousel from './applied-statistics/OverfittingCarousel';
import ROCLive from './applied-statistics/ROCLive';
import {
  SimulationPanel,
  SimulationConfig,
  SimulationResults,
  SimulationLabel,
} from '@/components/ui/simulation-panel';
import { SimulationMain } from '@/components/ui/simulation-main';
import { Slider } from '@/components/ui/slider';
import { mean, variance, randUniform } from '@/lib/stats-helpers';
import type { SimulationComponentProps } from '@/shared/types/simulation';

// Central Limit Theorem Simulation
function CentralLimitTheoremSim() {
  const [sampleSize, setSampleSize] = useState(10);
  const [numSamples, setNumSamples] = useState(500);
  const data = useMemo<number[]>(() => {
    const samples = [];
    for (let i = 0; i < numSamples; i++) {
      const sample = [];
      for (let j = 0; j < sampleSize; j++) {
        sample.push(randUniform(0, 1)); // uniform [0,1]
      }
      const sampleMean = mean(sample);
      samples.push(sampleMean);
    }
    return samples;
  }, [sampleSize, numSamples]);

  return (
    <SimulationPanel
      title="Central limit theorem"
      caption="Each sample contains n independent uniform draws between 0 and 1."
    >
      <SimulationConfig>
        <div>
          <SimulationLabel>Sample size n = {sampleSize}</SimulationLabel>
          <Slider
            aria-label="Sample size"
            min={1}
            max={100}
            step={1}
            value={[sampleSize]}
            onValueChange={([v]) => setSampleSize(v)}
          />
        </div>
        <div>
          <SimulationLabel>Samples · {numSamples}</SimulationLabel>
          <Slider
            aria-label="Number of samples"
            min={100}
            max={1000}
            step={50}
            value={[numSamples]}
            onValueChange={([v]) => setNumSamples(v)}
          />
        </div>
      </SimulationConfig>
      <SimulationMain>
        <CanvasChart
          data={[{ type: 'histogram', x: data, nbinsx: 40 }]}
          layout={{
            xaxis: { title: 'Sample mean', range: [0, 1] },
            yaxis: { title: 'Frequency' },
          }}
        />
      </SimulationMain>
      <SimulationResults>
        <p>
          Standard deviation of the means · {Math.sqrt(variance(data)).toFixed(3)} observed,{' '}
          {Math.sqrt(1 / (12 * sampleSize)).toFixed(3)} predicted
        </p>
      </SimulationResults>
    </SimulationPanel>
  );
}

function HypothesisTestingSim() {
  const [values, setValues] = useState(['1, 2, 3, 4, 5', '2, 3, 4, 5, 6']);
  const groups = values.map((value) => value.split(',').map((part) => (part.trim() ? Number(part) : NaN)));
  const valid = groups.every((group) => group.length >= 2 && group.every(Number.isFinite));
  const [a, b] = groups;
  const df = a.length + b.length - 2;
  const difference = mean(a) - mean(b);
  const pooled = ((a.length - 1) * variance(a) + (b.length - 1) * variance(b)) / df;
  const se = Math.sqrt(pooled * (1 / a.length + 1 / b.length));

  return (
    <SimulationPanel
      title="Two-sample t-test"
      caption="Enter independent samples with equal population variance. Separate values with commas."
    >
      <SimulationConfig>
        {values.map((value, i) => (
          <label key={i} className="flex-1 min-w-36">
            Group {i + 1}
            <input
              type="text"
              value={value}
              onChange={(event) => setValues(values.map((old, j) => (i === j ? event.target.value : old)))}
              className="mt-1 w-full p-2 bg-[var(--surface-2)] border border-[var(--border-strong)] rounded"
            />
          </label>
        ))}
      </SimulationConfig>
      {valid && (
        <SimulationMain>
          <CanvasChart
            data={groups.map((x, i) => ({
              mode: 'markers',
              x,
              y: x.map(() => i + 1),
              marker: { size: 11 },
            }))}
            layout={{
              height: 210,
              xaxis: { title: 'Observation' },
              yaxis: { tickvals: [1, 2], ticktext: ['Group 1', 'Group 2'], range: [0.5, 2.5] },
            }}
          />
        </SimulationMain>
      )}
      <SimulationResults>
        <p role="status">
          {!valid
            ? 'Enter at least two numbers per group.'
            : !Number.isFinite(difference / se)
              ? 'The t-statistic is undefined for these samples.'
              : `Mean difference ${difference.toFixed(3)} · SE ${se.toFixed(3)} · t(${df}) = ${(difference / se).toFixed(3)}`}
        </p>
      </SimulationResults>
    </SimulationPanel>
  );
}

export const APPLIED_STATS_SIMULATIONS: Record<string, React.ComponentType<SimulationComponentProps>> = {
  'applied-stats-sim-1': DataExploration,
  'applied-stats-sim-2': RegressionAnalysis,
  'applied-stats-sim-3': CentralLimitTheoremSim,
  'applied-stats-sim-4': HypothesisTestingSim,
  'applied-stats-sim-5': BayesianInference,
  'applied-stats-sim-6': ConfidenceIntervals,
  'applied-stats-sim-7': CorrelationAnalysis,
  'applied-stats-sim-8': BootstrapResampling,
  'which-average': WhichAverage,
  'weighted-mean': WeightedMean,
  'likelihood-surface': LikelihoodSurface,
  'poisson-to-gaussian': PoissonToGaussian,
  'accept-reject': AcceptReject,
  'monte-carlo-integration-stats': MonteCarloIntegrationStats,
  'residual-pattern': ResidualPattern,
  'variance-decomposition': VarianceDecomposition,
  'interaction-surface': InteractionSurface,
  'randomization-vs-blocking': RandomizationVsBlocking,
  'shrinkage-plot': ShrinkagePlot,
  'spaghetti-trajectory': SpaghettiTrajectory,
  'missingness-mechanisms': MissingnessMechanisms,
  'prior-influence': PriorInfluence,
  'profile-likelihood': ProfileLikelihood,
  'overfitting-carousel': OverfittingCarousel,
  'roc-live': ROCLive,
};

// ============ CO-LOCATED DESCRIPTIONS ============

export { STATS_DESCRIPTIONS } from '@/lib/simulation-descriptions';
