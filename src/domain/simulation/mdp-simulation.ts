import type { MDPSimulationParams, MDPSimulationResult } from '@/shared/types/simulation';
import { mulberry32 } from '@/lib/math';

export function runMDPSimulation({
  costPerUnfilled,
  setupCost,
  maxUnfilled,
  alpha,
  timeHorizon,
}: MDPSimulationParams): MDPSimulationResult {
  const nProbFill = 30;
  const nTrials = 20;
  const probFills: number[] = [];
  const avgCosts: number[] = [];
  const minCosts: number[] = [];
  const maxCosts: number[] = [];

  for (let i = 1; i <= nProbFill; i += 1) {
    probFills.push(Number((i * 0.03).toFixed(3)));
  }

  for (const p of probFills) {
    let totalCostSum = 0;
    let trialMin = Number.POSITIVE_INFINITY;
    let trialMax = Number.NEGATIVE_INFINITY;

    for (let trial = 0; trial < nTrials; trial += 1) {
      const rng = mulberry32(trial * 1000 + Math.round(p * 10000));
      let totalCost = 0;
      let unfilled = 0;

      for (let t = 0; t < timeHorizon; t += 1) {
        if (rng() < alpha) {
          unfilled += 1;
          if (unfilled > maxUnfilled) {
            unfilled = maxUnfilled;
          }
        }

        if (unfilled > 0 && rng() < p) {
          unfilled = 0;
          totalCost += setupCost;
        } else {
          totalCost += unfilled * costPerUnfilled;
        }
      }

      totalCostSum += totalCost;
      trialMin = Math.min(trialMin, totalCost);
      trialMax = Math.max(trialMax, totalCost);
    }

    avgCosts.push(totalCostSum / nTrials);
    minCosts.push(trialMin);
    maxCosts.push(trialMax);
  }

  let optIdx = 0;
  for (let i = 1; i < avgCosts.length; i += 1) {
    if (avgCosts[i] < avgCosts[optIdx]) {
      optIdx = i;
    }
  }

  return { probFills, avgCosts, minCosts, maxCosts, optIdx };
}
