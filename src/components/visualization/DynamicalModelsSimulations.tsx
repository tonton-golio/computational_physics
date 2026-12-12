"use client";

import React from 'react';
import HillFunction from './dynamical-models/HillFunction';
import GeneExpressionNoise from './dynamical-models/GeneExpressionNoise';
import BinomialDistribution from './dynamical-models/BinomialDistribution';
import PoissonDistribution from './dynamical-models/PoissonDistribution';
import MichaelisMenten from './dynamical-models/MichaelisMenten';
import SteadyStateRegulation from './dynamical-models/SteadyStateRegulation';
import LotkaVolterraSim from './dynamical-models/LotkaVolterraSim';
import BinomialPoissonComparison from './dynamical-models/BinomialPoissonComparison';
import BathtubDynamics from './dynamical-models/BathtubDynamics';
import LuriaDelbruckComparison from './dynamical-models/LuriaDelbruckComparison';
import BifurcationDiagram from './dynamical-models/BifurcationDiagram';
import Repressilator from './dynamical-models/Repressilator';
import ChemotaxisAdaptation from './dynamical-models/ChemotaxisAdaptation';
import ProteomeAllocation from './dynamical-models/ProteomeAllocation';
import PhasePlanePortrait from './dynamical-models/PhasePlanePortrait';
import BacterialLineageTree from './dynamical-models/BacterialLineageTree';
import GillespieTrajectory from './dynamical-models/GillespieTrajectory';
import ProductionDegradationCrossings from './dynamical-models/ProductionDegradationCrossings';
import NotchDeltaCheckerboard from './dynamical-models/NotchDeltaCheckerboard';
import MotifGallery from './dynamical-models/MotifGallery';
import type { SimulationComponentProps } from '@/shared/types/simulation';


export const DYNAMICAL_MODELS_SIMULATIONS: Record<string, React.ComponentType<SimulationComponentProps>> = {
  'hill-function': HillFunction,
  'gene-expression-noise': GeneExpressionNoise,
  'binomial-distribution': BinomialDistribution,
  'poisson-distribution': PoissonDistribution,
  'michaelis-menten': MichaelisMenten,
  'steady-state-regulation': SteadyStateRegulation,
  'lotka-volterra': LotkaVolterraSim,
  'binomial-poisson-comparison': BinomialPoissonComparison,
  'bathtub-dynamics': BathtubDynamics,
  'luria-delbruck-comparison': LuriaDelbruckComparison,
  'bifurcation-diagram': BifurcationDiagram,
  'repressilator': Repressilator,
  'chemotaxis-adaptation': ChemotaxisAdaptation,
  'proteome-allocation': ProteomeAllocation,
  'phase-plane-portrait': PhasePlanePortrait,
  'bacterial-lineage-tree': BacterialLineageTree,
  'gillespie-trajectory': GillespieTrajectory,
  'production-degradation-crossings': ProductionDegradationCrossings,
  'notch-delta-checkerboard': NotchDeltaCheckerboard,
  'motif-gallery': MotifGallery,
};

// ============ CO-LOCATED DESCRIPTIONS ============

export { DYNAMICAL_DESCRIPTIONS } from "@/lib/simulation-descriptions";
