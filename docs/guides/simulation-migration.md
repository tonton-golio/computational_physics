# Simulation migration inventory

On 12 December 2026 the 11 topic registries contained **192 IDs**. All use the [shared visualization standard](simulations.md#shared-visualization-standard). The gallery presents 191 distinct demos because `lu-decomposition` and `lu-decomp-demo` resolve to the same component. The inventory includes entries without a lesson placeholder.

**1. Schrödinger’s cat state** · `wigner-cat-state` · Quantum Optics

The cat state uses a common signed Wigner scale and legend in the heatmap and 3D surface. Its phase and displacement controls precede the plot. A live readout reports the state.

The following lists complete the migration. Each ID uses the same component entry point and frame. Demos that already followed the slot order inherited the visual changes through the shared components.

## Applied Statistics

[AppliedStatsSimulations.tsx](../../src/components/visualization/AppliedStatsSimulations.tsx)

2. Linear regression · `applied-stats-sim-1`
3. Normal distribution · `applied-stats-sim-2`
4. Central limit theorem · `applied-stats-sim-3`
5. Two-sample t-test · `applied-stats-sim-4`
6. Chi-squared grid search · `applied-stats-sim-5`
7. Maximum likelihood · `applied-stats-sim-6`
8. Sampling distributions · `applied-stats-sim-7`
9. Error propagation · `applied-stats-sim-8`
10. Which Average · `which-average`
11. Weighted Mean · `weighted-mean`
12. Likelihood Surface · `likelihood-surface`
13. Poisson To Gaussian · `poisson-to-gaussian`
14. Rejection sampling · `accept-reject`
15. Monte Carlo integral estimates · `monte-carlo-integration-stats`
16. Residual Pattern · `residual-pattern`
17. Variance Decomposition · `variance-decomposition`
18. Interaction Surface · `interaction-surface`
19. Randomization Vs Blocking · `randomization-vs-blocking`
20. Shrinkage Plot · `shrinkage-plot`
21. Spaghetti Trajectory · `spaghetti-trajectory`
22. Missingness Mechanisms · `missingness-mechanisms`
23. Prior Influence · `prior-influence`
24. Profile Likelihood · `profile-likelihood`
25. Overfitting Carousel · `overfitting-carousel`
26. ROC curve and decision threshold · `roc-live`

## Complex Physics

[ComplexPhysicsSimulations.tsx](../../src/components/visualization/ComplexPhysicsSimulations.tsx)

27. Conway’s Game of Life · `game-of-life`
28. Lorenz attractor · `lorenz-attractor`
29. Mandelbrot Fractal · `mandelbrot-fractal`
30. Ising Model · `ising-model`
31. Percolation · `percolation`
32. Bak–Sneppen model · `bak-sneppen`
33. Bet Hedging · `bet-hedging`
34. Hurst Exponent · `hurst-exponent`
35. Scale Free Network · `scale-free-network`
36. One-dimensional Ising chain · `phase-transition-ising-1d`
37. Bond percolation on a tree · `bethe-lattice`
38. Fractal Dimension · `fractal-dimension`
39. Random Walk First Return · `random-walk-first-return`
40. Sandpile Model · `sandpile-model`
41. Stock Variance · `stock-variance`
42. Two Level System · `two-level-system`
43. Landau Free Energy · `landau-free-energy`
44. Transfer Matrix · `transfer-matrix-demo`
45. Data Collapse · `data-collapse`
46. Vicsek Flocking · `vicsek-flocking`

## Continuum Mechanics

[ContinuumMechanicsSimulations.tsx](../../src/components/visualization/ContinuumMechanicsSimulations.tsx)

47. Stress Strain · `stress-strain-sim`
48. Finite elements for a loaded bar · `fem-1d-bar-sim`
49. Stress Strain Curve · `stress-strain-curve`
50. Mohr’s circle · `mohr-circle`
51. Elastic Wave · `elastic-wave`
52. Stress Tensor Diagram · `stress-tensor-diagram`
53. Hooke’s law · `hookes-law-diagram`
54. Density Fluctuations · `density-fluctuations`
55. Averaging Volume · `averaging-volume`
56. Deformation grid · `deformation-grid`
57. P and S waves · `ps-wave-animation`
58. Archimedes Stability · `archimedes-stability`
59. Bernoulli Streamline · `bernoulli-streamline`
60. Boundary Layer · `boundary-layer`
61. Newtonian and power-law pipe flow · `poiseuille-vs-power-law`
62. Dispersion Relation · `dispersion-relation`
63. Stokes Flow · `stokes-flow-demo`
64. Glacier Cross Section · `glacier-cross-section`
65. FEM Convergence · `fem-convergence`
66. Unified Map · `unified-map`

## Inverse Problems

[InverseProblemsSimulations.tsx](../../src/components/visualization/InverseProblemsSimulations.tsx)

67. Entropy · `entropy-demo`
68. KL Divergence · `kl-divergence`
69. Steepest Descent · `steepest-descent`
70. Linear Tomography · `linear-tomography`
71. Monte Carlo Integration · `monte-carlo-integration`
72. Tikhonov Regularization · `tikhonov-regularization`
73. Vertical Fault MCMC · `vertical-fault-mcmc`
74. Glacier Thickness MCMC · `glacier-thickness-mcmc`
75. Monte Carlo volume of a sphere · `sphere-in-cube-mc`
76. Prior, likelihood and posterior · `prior-likelihood-posterior`
77. Conjugate Gradient Race · `conjugate-gradient-race`
78. Constructing the L-curve · `l-curve-construction`
79. Ray Smearing Explorer · `ray-smearing-explorer`
80. Posterior Walker Arena · `posterior-walker-arena`
81. Tradeoff Cloud · `tradeoff-cloud`
82. Entropy and KL divergence · `entropy-kl-calculator`

## Quantum Optics

[QuantumOpticsSimulations.tsx](../../src/components/visualization/QuantumOpticsSimulations.tsx)

83. Wigner function of a coherent state · `wigner-coherent`
84. Wigner function of a number state · `wigner-number-state`
85. Wigner function of a squeezed state · `wigner-squeezed`
86. Phase Space States · `phase-space-states`
87. Phase Space Explorer · `phase-space-explorer`
88. Jaynes–Cummings revival · `jaynes-cummings-revival`
89. Vacuum Rabi Oscillation · `vacuum-rabi-oscillation`
90. TMSV Entanglement · `tmsv-entanglement`
91. Homodyne Tomography · `homodyne-tomography`

## Dynamical Models

[DynamicalModelsSimulations.tsx](../../src/components/visualization/DynamicalModelsSimulations.tsx)

92. Hill Function · `hill-function`
93. Gene Expression Noise · `gene-expression-noise`
94. Binomial Distribution · `binomial-distribution`
95. Poisson Distribution · `poisson-distribution`
96. Michaelis–Menten kinetics · `michaelis-menten`
97. Steady State Regulation · `steady-state-regulation`
98. Lotka–Volterra dynamics · `lotka-volterra`
99. Poisson limit of the binomial distribution · `binomial-poisson-comparison`
100. Bathtub Dynamics · `bathtub-dynamics`
101. Luria–Delbrück fluctuations · `luria-delbruck-comparison`
102. Bifurcation Diagram · `bifurcation-diagram`
103. Repressilator · `repressilator`
104. Chemotaxis Adaptation · `chemotaxis-adaptation`
105. Proteome Allocation · `proteome-allocation`
106. Phase Plane Portrait · `phase-plane-portrait`
107. Bacterial Lineage Tree · `bacterial-lineage-tree`
108. Gillespie Trajectory · `gillespie-trajectory`
109. Production Degradation Crossings · `production-degradation-crossings`
110. Notch–Delta pattern · `notch-delta-checkerboard`
111. Motif Gallery · `motif-gallery`

## Advanced Deep Learning

[AdvancedDeepLearningSimulations.tsx](../../src/components/visualization/AdvancedDeepLearningSimulations.tsx)

112. Principal component analysis · `adl-pca-demo`
113. Activations and their derivatives · `adl-activation-functions`
114. Convolution · `adl-convolution-demo`
115. Causal attention weights · `adl-attention-heatmap`
116. Optimizer Trajectories · `adl-optimizer-trajectories`
117. Latent Interpolation · `adl-latent-interpolation`
118. Backpropagation and the chain rule · `adl-backprop-flow`
119. Learning rate schedules · `adl-lr-schedule-comparison`
120. Regularization Effects · `adl-regularization-effects`
121. GAN Training Dynamics · `adl-gan-training-dynamics`
122. U-Net architecture · `adl-unet-architecture`
123. Double Descent · `adl-double-descent`
124. Loss landscape · `adl-loss-landscape`
125. Learning rate finder · `adl-lr-finder`
126. Receptive Field Growth · `adl-receptive-field-growth`
127. Filter Evolution · `adl-filter-evolution`
128. Skip Connection Ablation · `adl-skip-connection-ablation`
129. Image perturbations and class scores · `adl-adversarial-attack`

## Applied Machine Learning

[AppliedMachineLearningSimulations.tsx](../../src/components/visualization/AppliedMachineLearningSimulations.tsx)

130. Loss Functions · `aml-loss-functions`
131. Optimizer paths on a loss surface · `aml-loss-landscape`
132. Validation Split · `aml-validation-split`
133. Outliers and loss functions · `aml-loss-curves-outliers`
134. Tree Split Impurity · `aml-tree-split-impurity`
135. Tree ensembles for XOR · `aml-tree-ensemble-xor`
136. Tree Growth Steps · `aml-tree-growth-steps`
137. Random forest and single tree · `aml-forest-vs-single-tree`
138. PCA on correlated data · `aml-pca-correlated-data`
139. Explained Variance · `aml-explained-variance`
140. Swiss roll · PCA, t-SNE and UMAP · `aml-tsne-umap-comparison`
141. Backpropagation through layers · `aml-backprop-blame`
142. Forward and backward passes · `aml-forward-backward-pass`
143. Activation Gallery · `aml-activation-gallery`
144. Graph message passing · `aml-graph-message-passing`
145. RNN Memory Highway · `aml-rnn-memory-highway`
146. GAN distribution matching · `aml-gan-forger-arena`

## Scientific Computing

[ScientificComputingSimulations.tsx](../../src/components/visualization/ScientificComputingSimulations.tsx)

147. Least Squares · `least-squares-demo`
148. Reaction–diffusion patterns · `reaction-diffusion`
149. LU Decomposition · `lu-decomposition`
150. LU decomposition · `lu-decomp-demo`
151. Condition Number · `condition-number-demo`
152. Gaussian elimination · `gaussian-elim-demo`
153. Himmelblau 2D · `himmelblau-2d`
154. Newton 1D · `newton-1d`
155. Error vs step size · `error-vs-h`
156. Geometric Projection · `geometric-projection`
157. Basins Of Attraction · `basins-of-attraction`
158. Rosenbrock Banana · `rosenbrock-banana`
159. Aliasing and the Nyquist frequency · `aliasing-slider`
160. Stability Regions · `stability-regions`
161. Heat Equation 2D · `heat-equation-2d`

## Online Reinforcement Learning

[OnlineReinforcementSimulations.tsx](../../src/components/visualization/OnlineReinforcementSimulations.tsx)

162. Concentration Bounds · `concentration-bounds`
163. Bernoulli Trials · `bernoulli-trials`
164. Multi-armed bandit · `multi-armed-bandit`
165. Order processing in an MDP · `mdp-simulation`
166. Activation Functions · `activation-functions`
167. Stochastic Approximation · `stochastic-approximation`
168. CartPole learning curves · `cartpole-learning-curves`
169. Regret Growth Comparison · `regret-growth-comparison`
170. Follow-the-leader instability · `ftl-instability`
171. Hedge weights and regret · `hedge-weights-regret`
172. Bandit Regret Comparison · `bandit-regret-comparison`
173. Contextual bandits and EXP4 · `contextual-bandit-exp4`
174. Gridworld MDP · `gridworld-mdp`
175. DP Convergence · `dp-convergence`
176. Monte Carlo Convergence · `monte-carlo-convergence`
177. SARSA and Q-learning · `sarsa-vs-qlearning`
178. DQN Stability · `dqn-stability`
179. Average and discounted rewards · `average-reward-vs-discounted`
180. Blackjack Trajectory · `blackjack-trajectory`
181. Cliff Walking · `cliff-walking`
182. Replay Buffer Explorer · `replay-buffer-explorer`

## Eigenvalue Visualizations

[EigenvalueSimulations.tsx](../../src/components/visualization/EigenvalueSimulations.tsx)

183. Eigen Transformation · `eigen-transformation`
184. Power iteration · `power-method-animation`
185. Hermitian · `hermitian-demo`
186. Inverse Iteration · `inverse-iteration`
187. Gershgorin Circles · `gershgorin-circles`
188. Convergence Comparison · `convergence-comparison`
189. QR iteration · `qr-algorithm-animation`
190. Rayleigh quotient surface · `rayleigh-convergence`
191. Matrix Exponential · `matrix-exponential`
192. Characteristic Polynomial · `characteristic-polynomial`
