# Stochastic and Adversarial Bandits: UCB1 and EXP3

Select one of $K$ actions in each of $T$ rounds. Only the chosen reward is observed. Maximizing cumulative reward requires balancing exploration and exploitation.

## UCB1: optimism in the face of uncertainty

Assume each arm produces independent, identically distributed rewards in $[0,1]$. Pull each arm once. Then select the arm with the largest upper confidence index.

$$
a_t \in \arg\max_a \left[\widehat{\mu}_a(t) + \sqrt{\frac{2\log t}{n_a(t)}}\right].
$$

Here $\widehat{\mu}_a(t)$ is arm $a$'s empirical mean reward, and $n_a(t)$ is how many times you've pulled it. The square root term is the "optimism bonus" -- big when $n_a(t)$ is small (you haven't tried this arm much) and shrinking as you pull more and get better estimates.

The regret depends on the gaps between arms. If arm $a$ has suboptimality gap $\Delta_a$ (how much worse it is than the best), then

$$
\mathbb E[R_T] = O\!\left(\sum_{a:\Delta_a>0}\frac{\log T}{\Delta_a}\right).
$$

UCB1 typically samples arms with small gaps more often. A gap-independent bound on expected regret is $O(\sqrt{KT\log T})$.

## EXP3: when the world is adversarial

EXP3 samples from a mixture of normalized arm weights and uniform exploration. Given a loss vector fixed before sampling arm $A_t$ from $p_t$, the estimate $\mathbf 1\{A_t=i\}\ell_t(A_t)/p_t(i)$ has expectation $\ell_t(i)$. Small sampling probabilities increase the variance.

Multiply each arm’s weight by the exponential of its estimated loss times $-\eta$. With suitable parameters and losses in $[0,1]$ fixed in advance, the expected regret satisfies

$$
\mathbb E[R_T] = O(\sqrt{KT\log K}).
$$

For $2\le K\le T$, the minimax lower bound is $\Omega(\sqrt{KT})$. EXP3 is within a factor of order $\sqrt{\log K}$.

[[simulation multi-armed-bandit]]
[[simulation bandit-regret-comparison]]
[[simulation bernoulli-trials]]

## Challenge

EXP3 achieves $O(\sqrt{KT \log K})$ regret. The lower bound is $\Omega(\sqrt{KT})$. The gap is $\sqrt{\log K}$. Design an argument for why this gap might or might not be closable. Then implement EXP3 on a synthetic adversarial instance where the adversary cycles through arms, and plot cumulative regret against the upper bound. How tight is the bound in practice?
