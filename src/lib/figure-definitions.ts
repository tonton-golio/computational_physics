// Plain metadata shared by lesson pages, simulation hosts and PDF export.
export const COMPLEX_FIGURES: Record<string, { src: string; caption: string }> = {};

export const INVERSE_FIGURES: Record<string, { src: string; caption: string }> = {
  'vertical-fault-diagram': {
    src: '/figures/vertical-fault-diagram.svg',
    caption: 'Simplified geometry used in vertical-fault inversion.',
  },
  'glacier-valley-diagram': {
    src: '/figures/glacier-valley-diagram.svg',
    caption: 'Glacier valley cross-section used in thickness inversion.',
  },
};

export const ADL_FIGURES: Record<string, { src: string; caption: string }> = {};

export const AML_FIGURES: Record<string, { src: string; caption: string }> = {
  'aml-loss-outlier-comparison': {
    src: '/figures/aml-loss-outlier-comparison.svg',
    caption: 'Loss function comparison under outliers. MSE fit is dragged toward the three red outlier points; MAE and Huber fits stay anchored to the blue data majority. Bottom-right panel shows the penalty curves — MSE grows quadratically, MAE linearly, and Huber transitions smoothly between the two.',
  },
  'aml-tree-growth-steps': {
    src: '/figures/aml-tree-growth-steps.svg',
    caption: 'Decision tree recursive partitioning in four steps. Step 0: unsplit data with Gini 0.5. Steps 1-3: successive axis-aligned splits reduce impurity to zero, partitioning blue and amber classes into pure leaf regions.',
  },
  'aml-activation-gallery': {
    src: '/figures/aml-activation-gallery.svg',
    caption: 'Activation function gallery. Top row: function curves (solid) with derivative overlays (dashed). Bottom row: gradient-flow heatmaps through 20 layers.',
  },
  'aml-numeric-forward-backward': {
    src: '/figures/aml-numeric-forward-backward.svg',
    caption: 'Numeric forward and backward pass through a 2-3-1 MLP showing gradient magnitudes shrinking from output to input.',
  },
};

export const ORL_FIGURES: Record<string, { src: string; caption: string }> = {};

export const EIGEN_FIGURES: Record<string, { src: string; caption: string }> = {};

export const FIGURE_DEFS: Record<string, { src: string; caption: string }> = {
  ...COMPLEX_FIGURES,
  ...INVERSE_FIGURES,
  ...ADL_FIGURES,
  ...AML_FIGURES,
  ...ORL_FIGURES,
  ...EIGEN_FIGURES,
};
