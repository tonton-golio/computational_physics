export interface TopicConfig {
  title: string;
  description: string;
  difficulty: "Beginner" | "Intermediate" | "Advanced" | "Expert";
  color: string;
  relatedTopics?: string[];
}

export const TOPICS = {
  "quantum-optics": {
    title: "Quantum Optics",
    description: "Connect photon counts and field quadratures to the quantum state of light.",
    difficulty: "Expert",
    color: "bg-purple-100 text-purple-800",
    relatedTopics: ["complex-physics", "scientific-computing", "advanced-deep-learning"],
  },
  "continuum-mechanics": {
    title: "Continuum Mechanics",
    description: "Solve for deformation in solids and velocity fields in fluids.",
    difficulty: "Expert",
    color: "bg-blue-100 text-blue-800",
    relatedTopics: ["dynamical-models", "scientific-computing", "inverse-problems", "complex-physics"],
  },
  "inverse-problems": {
    title: "Inverse Problems",
    description: "Infer model parameters from noisy or incomplete measurements.",
    difficulty: "Advanced",
    color: "bg-green-100 text-green-800",
    relatedTopics: ["applied-statistics", "scientific-computing", "continuum-mechanics", "dynamical-models"],
  },
  "complex-physics": {
    title: "Complex Physics",
    description: "Simulate spin lattices, percolation and collective motion.",
    difficulty: "Intermediate",
    color: "bg-orange-100 text-orange-800",
    relatedTopics: ["dynamical-models", "quantum-optics", "continuum-mechanics", "applied-statistics"],
  },
  "scientific-computing": {
    title: "Scientific Computing",
    description: "Test convergence, stability and roundoff in numerical solvers.",
    difficulty: "Intermediate",
    color: "bg-cyan-100 text-cyan-800",
    relatedTopics: ["applied-statistics", "inverse-problems", "continuum-mechanics", "advanced-deep-learning", "online-reinforcement-learning"],
  },
  "online-reinforcement-learning": {
    title: "Online and Reinforcement Learning",
    description: "Balance exploration against reward in bandits and Markov decision processes.",
    difficulty: "Intermediate",
    color: "bg-pink-100 text-pink-800",
    relatedTopics: ["advanced-deep-learning", "applied-statistics", "scientific-computing", "dynamical-models"],
  },
  "advanced-deep-learning": {
    title: "Advanced Deep Learning",
    description: "Compare how convolution, attention and latent variables encode structure.",
    difficulty: "Advanced",
    color: "bg-red-100 text-red-800",
    relatedTopics: ["online-reinforcement-learning", "scientific-computing", "applied-statistics", "quantum-optics"],
  },
  "applied-statistics": {
    title: "Applied Statistics",
    description: "Estimate parameters, quantify uncertainty and test models against data.",
    difficulty: "Beginner",
    color: "bg-yellow-100 text-yellow-800",
    relatedTopics: ["scientific-computing", "inverse-problems", "online-reinforcement-learning", "advanced-deep-learning", "complex-physics"],
  },
  "applied-machine-learning": {
    title: "Applied Machine Learning",
    description: "Fit and evaluate predictive models, from decision trees to neural networks.",
    difficulty: "Intermediate",
    color: "bg-indigo-100 text-indigo-800",
    relatedTopics: ["advanced-deep-learning", "applied-statistics", "scientific-computing", "online-reinforcement-learning", "complex-physics"],
  },
  "dynamical-models": {
    title: "Dynamical Models",
    description: "Compare rate equations with stochastic models of gene expression.",
    difficulty: "Beginner",
    color: "bg-teal-100 text-teal-800",
    relatedTopics: ["continuum-mechanics", "complex-physics", "inverse-problems", "online-reinforcement-learning"],
  },
} as const satisfies Record<string, TopicConfig>;

export type TopicId = keyof typeof TOPICS;
