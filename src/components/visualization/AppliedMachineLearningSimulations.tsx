"use client";

import React from 'react';
import LossFunctionsDemo from './applied-machine-learning/LossFunctionsDemo';
import ValidationSplitDemo from './applied-machine-learning/ValidationSplitDemo';
import TreeSplitImpurityDemo from './applied-machine-learning/TreeSplitImpurityDemo';
import PcaCorrelatedDataDemo from './applied-machine-learning/PcaCorrelatedDataDemo';
import ExplainedVarianceDemo from './applied-machine-learning/ExplainedVarianceDemo';
import LossLandscapeExplorer from './applied-machine-learning/LossLandscapeExplorer';
import XorEnsembleArena from './applied-machine-learning/XorEnsembleArena';
import SwissRollExplorer from './applied-machine-learning/SwissRollExplorer';
import BackpropBlameGame from './applied-machine-learning/BackpropBlameGame';
import RnnMemoryHighway from './applied-machine-learning/RnnMemoryHighway';
import GnnMessagePassingLive from './applied-machine-learning/GnnMessagePassingLive';
import GanForgerArena from './applied-machine-learning/GanForgerArena';
import LossCurvesOutliers from './applied-machine-learning/LossCurvesOutliers';
import TreeGrowthSteps from './applied-machine-learning/TreeGrowthSteps';
import ForestVsSingleTree from './applied-machine-learning/ForestVsSingleTree';
import ForwardBackwardPass from './applied-machine-learning/ForwardBackwardPass';
import ActivationGallery from './applied-machine-learning/ActivationGallery';
import type { SimulationComponentProps } from '@/shared/types/simulation';


export const APPLIED_MACHINE_LEARNING_SIMULATIONS: Record<string, React.ComponentType<SimulationComponentProps>> = {
  // Lesson 01 – Loss Functions and Optimization
  'aml-loss-functions': LossFunctionsDemo,
  'aml-loss-landscape': LossLandscapeExplorer,
  'aml-validation-split': ValidationSplitDemo,
  'aml-loss-curves-outliers': LossCurvesOutliers,

  // Lesson 02 – Decision Trees and Ensemble Methods
  'aml-tree-split-impurity': TreeSplitImpurityDemo,
  'aml-tree-ensemble-xor': XorEnsembleArena,
  'aml-tree-growth-steps': TreeGrowthSteps,
  'aml-forest-vs-single-tree': ForestVsSingleTree,

  // Lesson 03 – Dimensionality Reduction
  'aml-pca-correlated-data': PcaCorrelatedDataDemo,
  'aml-explained-variance': ExplainedVarianceDemo,
  'aml-tsne-umap-comparison': SwissRollExplorer,

  // Lesson 04 – Neural Network Fundamentals
  'aml-backprop-blame': BackpropBlameGame,
  'aml-forward-backward-pass': ForwardBackwardPass,
  'aml-activation-gallery': ActivationGallery,

  // Lesson 05 – Graph Neural Networks
  'aml-graph-message-passing': GnnMessagePassingLive,

  // Lesson 06 – Recurrent Neural Networks
  'aml-rnn-memory-highway': RnnMemoryHighway,

  // Lesson 07 – Generative Adversarial Networks
  'aml-gan-forger-arena': GanForgerArena,
};

// ============ CO-LOCATED DESCRIPTIONS ============

export { AML_DESCRIPTIONS } from "@/lib/simulation-descriptions";

export { AML_FIGURES } from "@/lib/figure-definitions";
