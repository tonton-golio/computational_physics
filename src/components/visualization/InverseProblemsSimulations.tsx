"use client";

import React from 'react';
import EntropyDemo from './inverse-problems/EntropyDemo';
import KLDivergence from './inverse-problems/KLDivergence';
import SteepestDescent from './inverse-problems/SteepestDescent';
import LinearTomography from './inverse-problems/LinearTomography';
import MonteCarloIntegration from './inverse-problems/MonteCarloIntegration';
import TikhonovRegularization from './inverse-problems/TikhonovRegularization';
import VerticalFaultMCMC from './inverse-problems/VerticalFaultMCMC';
import GlacierThicknessMCMC from './inverse-problems/GlacierThicknessMCMC';
import SphereInCubeMC from './inverse-problems/SphereInCubeMC';
import PriorLikelihoodPosterior from './inverse-problems/PriorLikelihoodPosterior';
import ConjugateGradientRace from './inverse-problems/ConjugateGradientRace';
import LCurveConstruction from './inverse-problems/LCurveConstruction';
import RaySmearingExplorer from './inverse-problems/RaySmearingExplorer';
import PosteriorWalkerArena from './inverse-problems/PosteriorWalkerArena';
import TradeoffCloud from './inverse-problems/TradeoffCloud';
import EntropyKLCalculator from './inverse-problems/EntropyKLCalculator';
import type { SimulationComponentProps } from '@/shared/types/simulation';


export const INVERSE_PROBLEMS_SIMULATIONS: Record<string, React.ComponentType<SimulationComponentProps>> = {
  'entropy-demo': EntropyDemo,
  'kl-divergence': KLDivergence,
  'steepest-descent': SteepestDescent,
  'linear-tomography': LinearTomography,
  'monte-carlo-integration': MonteCarloIntegration,
  'tikhonov-regularization': TikhonovRegularization,
  'vertical-fault-mcmc': VerticalFaultMCMC,
  'glacier-thickness-mcmc': GlacierThicknessMCMC,
  'sphere-in-cube-mc': SphereInCubeMC,
  'prior-likelihood-posterior': PriorLikelihoodPosterior,
  'conjugate-gradient-race': ConjugateGradientRace,
  'l-curve-construction': LCurveConstruction,
  'ray-smearing-explorer': RaySmearingExplorer,
  'posterior-walker-arena': PosteriorWalkerArena,
  'tradeoff-cloud': TradeoffCloud,
  'entropy-kl-calculator': EntropyKLCalculator,
};

// ============ CO-LOCATED DESCRIPTIONS ============

export { INVERSE_DESCRIPTIONS } from "@/lib/simulation-descriptions";

export { INVERSE_FIGURES } from "@/lib/figure-definitions";
