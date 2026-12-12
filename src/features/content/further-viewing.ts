import type { TopicId } from '@/lib/topic-config';

interface VideoReference {
  url: string;
  title: string;
  channel: string;
  note: string;
}

export const FURTHER_VIEWING = {
  'advanced-deep-learning': [
    {
      url: 'https://www.youtube.com/watch?v=wjZofJX0v4M',
      title: 'Transformers, the tech behind LLMs | Deep Learning Chapter 5',
      channel: '3Blue1Brown',
      note: 'Visual walkthrough of the transformer architecture behind LLMs.',
    },
    {
      url: 'https://www.youtube.com/watch?v=eMlx5fFNoYc',
      title: 'Attention in transformers, step-by-step | Deep Learning Chapter 6',
      channel: '3Blue1Brown',
      note: 'Step-by-step geometric intuition for self-attention.',
    },
    {
      url: 'https://www.youtube.com/watch?v=kCc8FmEb1nY',
      title: "Let's build GPT: from scratch, in code, spelled out.",
      channel: 'Andrej Karpathy',
      note: 'Builds a GPT from scratch in code; the definitive hands-on transformer lecture.',
    },
    {
      url: 'https://www.youtube.com/watch?v=9zKuYvjFFS8',
      title: 'Variational Autoencoders',
      channel: 'Arxiv Insights',
      note: 'Clear intuition for VAEs, latent spaces and the reparameterization trick.',
    },
    {
      url: 'https://www.youtube.com/watch?v=HGYYEUSm-0Q',
      title: 'Ian Goodfellow: Generative Adversarial Networks (NIPS 2016 tutorial)',
      channel: 'Steven Van Vaerenbergh',
      note: 'The inventor of GANs on adversarial training (NIPS 2016 tutorial).',
    },
  ],
  'applied-machine-learning': [
    {
      url: 'https://www.youtube.com/watch?v=aircAruvnKk',
      title: 'But what is a neural network? | Deep learning chapter 1',
      channel: '3Blue1Brown',
      note: 'The classic visual introduction to neural networks.',
    },
    {
      url: 'https://www.youtube.com/watch?v=IHZwWFHWa-w',
      title: 'Gradient descent, how neural networks learn | Deep Learning Chapter 2',
      channel: '3Blue1Brown',
      note: 'How gradient descent trains a network, visualized.',
    },
    {
      url: 'https://www.youtube.com/watch?v=_L39rN6gz7Y',
      title: 'Decision and Classification Trees, Clearly Explained!!!',
      channel: 'StatQuest with Josh Starmer',
      note: 'Decision and classification trees, clearly explained.',
    },
    {
      url: 'https://www.youtube.com/watch?v=J4Wdy0Wc_xQ',
      title: 'StatQuest: Random Forests Part 1 - Building, Using and Evaluating',
      channel: 'StatQuest with Josh Starmer',
      note: 'Building, using and evaluating random forests.',
    },
    {
      url: 'https://www.youtube.com/watch?v=FgakZw6K1QQ',
      title: 'StatQuest: Principal Component Analysis (PCA), Step-by-Step',
      channel: 'StatQuest with Josh Starmer',
      note: 'PCA step by step, from projections to explained variance.',
    },
  ],
  'applied-statistics': [
    {
      url: 'https://www.youtube.com/watch?v=HZGCoVF3YvM',
      title: 'Bayes theorem, the geometry of changing beliefs',
      channel: '3Blue1Brown',
      note: "Bayes' theorem as the geometry of updating beliefs.",
    },
    {
      url: 'https://www.youtube.com/watch?v=zeJD6dqJ5lo',
      title: 'But what is the Central Limit Theorem?',
      channel: '3Blue1Brown',
      note: 'Why sums of random variables tend to a Gaussian.',
    },
    {
      url: 'https://www.youtube.com/watch?v=vemZtEM63GY',
      title: 'p-values: What they are and how to interpret them',
      channel: 'StatQuest with Josh Starmer',
      note: 'What p-values are, and how not to misread them.',
    },
    {
      url: 'https://www.youtube.com/watch?v=R13BD8qKeTg',
      title: 'The Bayesian Trap',
      channel: 'Veritasium',
      note: 'Bayesian reasoning and its everyday pitfalls.',
    },
    {
      url: 'https://www.youtube.com/watch?v=VPZD_aij8H0',
      title: '1. Introduction to Statistics',
      channel: 'MIT OpenCourseWare',
      note: 'MIT 18.650 Statistics for Applications, lecture 1.',
    },
  ],
  'complex-physics': [
    {
      url: 'https://www.youtube.com/watch?v=a-767WnbaCQ',
      title: 'Percolation: a Mathematical Phase Transition',
      channel: 'Spectral Collective',
      note: 'Percolation as a mathematical phase transition.',
    },
    {
      url: 'https://www.youtube.com/watch?v=nqbWVoZVOfQ',
      title: 'Lecture 1: Coarse-Graining, Renormalization & Universality',
      channel: 'Santa Fe Institute',
      note: 'Santa Fe Institute lecture on coarse-graining, renormalization and universality.',
    },
    {
      url: 'https://www.youtube.com/watch?v=EAoK9doGhPI',
      title: 'An introduction to self organised criticality - Deepak Dhar',
      channel: 'Complex Systems and Dynamics, IIT Madras',
      note: "Deepak Dhar's introduction to self-organized criticality and sandpiles.",
    },
    {
      url: 'https://www.youtube.com/watch?v=CYlon2tvywA',
      title: 'Can you really reach anyone in 6 steps?',
      channel: 'Veritasium',
      note: 'Small-world networks and six degrees of separation.',
    },
    {
      url: 'https://www.youtube.com/watch?v=gB9n2gHsHN4',
      title: 'Fractals are typically not self-similar',
      channel: '3Blue1Brown',
      note: 'Fractal dimension, and why fractals are rarely exactly self-similar.',
    },
  ],
  'continuum-mechanics': [
    {
      url: 'https://www.youtube.com/watch?v=f5liqUk0ZTw',
      title: "What's a Tensor?",
      channel: 'Dan Fleisch',
      note: 'The best short explanation of what a tensor really is.',
    },
    {
      url: 'https://www.youtube.com/watch?v=aQf6Q8t1FQE',
      title: 'An Introduction to Stress and Strain',
      channel: 'The Efficient Engineer',
      note: 'Stress, strain and the elastic response of materials.',
    },
    {
      url: 'https://www.youtube.com/watch?v=VvDJyhYSJv8',
      title: 'Understanding Viscosity',
      channel: 'The Efficient Engineer',
      note: 'Viscosity and Newtonian versus non-Newtonian fluids.',
    },
    {
      url: 'https://www.youtube.com/watch?v=eQ-fl8PdSrU',
      title: 'The Navier-Stokes Equation, Built From Scratch',
      channel: 'Physics Explained',
      note: 'Derives the Navier-Stokes equation from first principles.',
    },
    {
      url: 'https://www.youtube.com/watch?v=GHjopp47vvQ',
      title: 'Understanding the Finite Element Method',
      channel: 'The Efficient Engineer',
      note: 'How the finite element method discretizes continuum problems.',
    },
  ],
  'dynamical-models': [
    {
      url: 'https://www.youtube.com/watch?v=Z__BHVFP0Lk',
      title: 'Systems Biology Lecture 1',
      channel: 'Weizmann Institute of Science',
      note: "Uri Alon's systems biology course, lecture 1 (Weizmann Institute).",
    },
    {
      url: 'https://www.youtube.com/watch?v=oh2fvFd_CgY',
      title: 'Systems biology course 2014 Uri Alon - lecture 3: FFL and more',
      channel: 'אורי מעבדה',
      note: 'Uri Alon on feed-forward loops and network motifs.',
    },
    {
      url: 'https://www.youtube.com/watch?v=So6MK_FcP4E',
      title: '15. Gene Regulatory Networks',
      channel: 'MIT OpenCourseWare',
      note: 'MIT OpenCourseWare lecture on gene regulatory networks.',
    },
    {
      url: 'https://www.youtube.com/watch?v=p_di4Zn4wz4',
      title: "Differential equations, a tourist's guide | DE1",
      channel: '3Blue1Brown',
      note: "A tourist's guide to differential equations and phase space.",
    },
    {
      url: 'https://www.youtube.com/watch?v=DJD4SF1fsTA',
      title: 'Michael Elowitz - IUBMB Jubilee Lecture - 4th Molecular Biosystems Conference (2025)',
      channel: 'Molecular Biosystems Conference',
      note: 'Michael Elowitz on dynamic, noisy gene circuits in single cells.',
    },
  ],
  'inverse-problems': [
    {
      url: 'https://www.youtube.com/watch?v=gXbThCXjZFM',
      title: 'Singular Value Decomposition (SVD): Overview',
      channel: 'Steve Brunton',
      note: 'SVD overview: the workhorse behind least squares and truncated inversion.',
    },
    {
      url: 'https://www.youtube.com/watch?v=kg2zn06CuS8',
      title: 'Applied Linear Algebra:  Solvability & Regularization',
      channel: 'Nathan Kutz',
      note: 'Solvability and regularization of ill-posed linear systems.',
    },
    {
      url: 'https://www.youtube.com/watch?v=65LMqRUaGo0',
      title:
        'CT Reconstruction: (Radon transform, Fourier Slice Theorem, & Convolution Backprojection)',
      channel: 'JP Academia',
      note: 'Radon transform, Fourier slice theorem and filtered backprojection.',
    },
    {
      url: 'https://www.youtube.com/watch?v=gtHo3Yz1T1k',
      title: 'Seismic Tomography, Fly-through of a seismic tomography model of Earth',
      channel: 'Seismology Oxford',
      note: "A fly-through of a seismic tomography model of Earth's interior.",
    },
    {
      url: 'https://www.youtube.com/watch?v=yApmR-c_hKU',
      title: 'Markov Chain Monte Carlo (MCMC) : Data Science Concepts',
      channel: 'ritvikmath',
      note: 'Markov chain Monte Carlo for sampling posteriors, explained.',
    },
  ],
  'online-reinforcement-learning': [
    {
      url: 'https://www.youtube.com/watch?v=2pWv7GOvuf0',
      title: 'RL Course by David Silver - Lecture 1: Introduction to Reinforcement Learning',
      channel: 'Google DeepMind',
      note: "David Silver's DeepMind RL course, lecture 1: introduction.",
    },
    {
      url: 'https://www.youtube.com/watch?v=sGuiWX07sKw',
      title: 'RL Course by David Silver - Lecture 9: Exploration and Exploitation',
      channel: 'Google DeepMind',
      note: 'David Silver on exploration vs exploitation, bandits and UCB.',
    },
    {
      url: 'https://www.youtube.com/watch?v=IWzErYm8Lyk',
      title:
        'A Second Course in Algorithms (Lecture 11: Online Learning and the Multiplicative Weights Algorithm)',
      channel: 'Tim Roughgarden Lectures',
      note: 'Tim Roughgarden on online learning and multiplicative weights (Hedge).',
    },
    {
      url: 'https://www.youtube.com/watch?v=qhRNvCVVJaA',
      title: 'Q-Learning Explained - A Reinforcement Learning Technique',
      channel: 'deeplizard',
      note: 'Q-learning and the Bellman update, explained.',
    },
    {
      url: 'https://www.youtube.com/watch?v=mYZlV44UzLc',
      title: 'AlphaZero Explained 1: How it Solves "Explore vs Exploit" [UCB Algorithm]',
      channel: 'Prof Mihai Nica',
      note: 'The UCB algorithm and explore-vs-exploit, as used in AlphaZero.',
    },
  ],
  'quantum-optics': [
    {
      url: 'https://www.youtube.com/watch?v=MzRCDLre1b4',
      title: 'Some light quantum mechanics (with minutephysics)',
      channel: '3Blue1Brown',
      note: 'Polarization, photons and the quantum state of light.',
    },
    {
      url: 'https://www.youtube.com/watch?v=3RGYj06NSTI',
      title: '9. The Harmonic Oscillator: Creation and Annihilation Operators',
      channel: 'MIT OpenCourseWare',
      note: 'MIT 8.04: the harmonic oscillator via creation and annihilation operators, the basis of field quantization.',
    },
    {
      url: 'https://www.youtube.com/watch?v=Agu68RGaoWM',
      title: '1. Introduction to Atomic Physics',
      channel: 'MIT OpenCourseWare',
      note: 'MIT 8.421 (Wolfgang Ketterle): introduction to atomic physics and atom-light interaction.',
    },
    {
      url: 'https://www.youtube.com/watch?v=uZDhCW-PTRM',
      title: 'Breaking The Heisenberg Uncertainty Principle',
      channel: 'PBS Space Time',
      note: 'Squeezed light, and how LIGO beats the quantum noise limit.',
    },
    {
      url: 'https://www.youtube.com/watch?v=ld2r2IMt4vg',
      title: 'Hong-Ou-Mandel Effect',
      channel: 'Quantum Light University of Sheffield',
      note: 'The Hong-Ou-Mandel two-photon interference effect.',
    },
  ],
  'scientific-computing': [
    {
      url: 'https://www.youtube.com/watch?v=J7DzL2_Na80',
      title: '1. The Geometry of Linear Equations',
      channel: 'MIT OpenCourseWare',
      note: 'Gilbert Strang, MIT 18.06 lecture 1: the geometry of linear equations.',
    },
    {
      url: 'https://www.youtube.com/watch?v=spUNpyF58BY',
      title: 'But what is the Fourier Transform?  A visual introduction.',
      channel: '3Blue1Brown',
      note: 'A visual introduction to the Fourier transform.',
    },
    {
      url: 'https://www.youtube.com/watch?v=h7apO7q16V0',
      title: 'The Fast Fourier Transform (FFT): Most Ingenious Algorithm Ever?',
      channel: 'Reducible',
      note: 'How the FFT works, derived step by step.',
    },
    {
      url: 'https://www.youtube.com/watch?v=nmgFG7PUHfo',
      title: 'The Most Underrated Algorithm',
      channel: 'Veritasium',
      note: 'The history and impact of the FFT.',
    },
    {
      url: 'https://www.youtube.com/watch?v=5CXhHx56COo',
      title: 'ME564 Lecture 18:  Runge-Kutta integration of ODEs and the Lorenz equation',
      channel: 'Steve Brunton',
      note: 'Steve Brunton on Runge-Kutta integration of ODEs and the Lorenz system.',
    },
  ],
} satisfies Record<TopicId, VideoReference[]>;
