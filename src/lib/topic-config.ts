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
    description: "Describe light with photon counts, field quadratures and atom–field interactions.",
    difficulty: "Expert",
    color: "bg-purple-100 text-purple-800",
    relatedTopics: ["complex-physics", "scientific-computing", "advanced-deep-learning"],
  },
  "continuum-mechanics": {
    title: "Continuum Mechanics",
    description: "Calculate stress, deformation and flow in continuous materials.",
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
    description: "Trace phase transitions, clusters and collective motion back to local rules.",
    difficulty: "Intermediate",
    color: "bg-orange-100 text-orange-800",
    relatedTopics: ["dynamical-models", "quantum-optics", "continuum-mechanics", "applied-statistics"],
  },
  "scientific-computing": {
    title: "Scientific Computing",
    description: "Solve equations numerically and estimate the error in the result.",
    difficulty: "Intermediate",
    color: "bg-cyan-100 text-cyan-800",
    relatedTopics: ["applied-statistics", "inverse-problems", "continuum-mechanics", "advanced-deep-learning", "online-reinforcement-learning"],
  },
  "online-reinforcement-learning": {
    title: "Online Reinforcement Learning",
    description: "Study regret, exploration and decisions with delayed rewards.",
    difficulty: "Intermediate",
    color: "bg-pink-100 text-pink-800",
    relatedTopics: ["advanced-deep-learning", "applied-statistics", "scientific-computing", "dynamical-models"],
  },
  "advanced-deep-learning": {
    title: "Advanced Deep Learning",
    description: "Compare convolution, attention and latent-variable models through their training dynamics.",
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
    description: "Compare rates, fluctuations and feedback in models of cellular dynamics.",
    difficulty: "Beginner",
    color: "bg-teal-100 text-teal-800",
    relatedTopics: ["continuum-mechanics", "complex-physics", "inverse-problems", "online-reinforcement-learning"],
  },
} as const satisfies Record<string, TopicConfig>;

export type TopicId = keyof typeof TOPICS;
