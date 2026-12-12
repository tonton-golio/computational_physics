# Online RL in Average-Reward and Discounted Settings

A sensor takes 100 seconds to warm up. After that it produces one usable reading per second. How much does that delay matter if you plan to run for an hour? What if you might have to stop at any moment?

## Discounted RL: the quick version

In the discounted setting, you optimize

$$
\mathbb{E}\left[\sum_{t=0}^{\infty}\gamma^t r_t\right].
$$

The discount factor $\gamma < 1$ keeps the sum finite. Rewards far in the future are worth exponentially less. All the value functions, Bellman equations, and algorithms we've covered work in this framework.

But for many continuing tasks, what you really care about is simpler: over the long run, what's my average reward per step?

## Average-reward RL: the steady-state view

In the average-reward formulation, you target the **long-run gain**:

$$
g^\pi(s)=\lim_{T\to\infty}\frac{1}{T}\mathbb{E}\left[\sum_{t=1}^{T}r_t \mid s_1=s\right].
$$

That's the average reward per step, in the limit. In a finite model where every state can reach every other under the chosen policy, the gain is independent of the starting state. If the policy traps you in one of several isolated regions, each region can instead have its own gain.

## Measuring the cost of warming up

For the sensor above, after $T>100$ steps the ordinary mean is $(T-100)/T$. The chart also shows a **normalized** discounted mean. Divide the discounted sum by the sum of its weights so that a sensor working from the first second would score one.

$$
\frac{\sum_{t=100}^{T-1}\gamma^t}{\sum_{t=0}^{T-1}\gamma^t}
=\frac{\gamma^{100}-\gamma^T}{1-\gamma^T}.
$$

Set **Horizon** to 200. The running mean is $1/2$, while the discounted mean with $\gamma=0.99$ is about 0.27. Raise the horizon to 3,000. The running mean approaches one, but the discounted mean approaches $0.99^{100}\approx0.366$. Its clock still starts at the beginning of the warmup.

[[simulation average-reward-vs-discounted]]

Now imagine a second sensor that works immediately but yields a usable reading with probability 0.5 each second. Which sensor wins on long-run throughput? Which has the higher expected discounted mean?

## Gain and bias: steady state plus transient

The **gain-bias decomposition** splits value into two pieces. The **gain** $g^\pi$ captures steady-state average reward. The **bias** $h^\pi(s)$ captures the transient advantage -- how much better or worse it is to start in state $s$ compared to steady state.

Together they satisfy a Bellman-like equation: $g^\pi + h^\pi(s) = r^\pi(s) + \sum_{s'} P^\pi(s'|s) h^\pi(s')$. The gain is the horizontal line of steady-state performance. The bias tells you how far above or below that line you start.

Picture cumulative reward over time. After a while, the curve becomes roughly a straight line with slope $g^\pi$. Bias differences capture the head start from choosing one starting state over another. Adding a constant to every bias leaves the equation unchanged, so you can set one reference state's bias to zero.

## Regret in online RL

Now here's where the circle closes. Bring the online learning perspective to RL, and regret compares your cumulative reward to the optimal policy. You don't know the transition probabilities. You have to learn them by exploring. Regret measures how much reward you sacrifice during the learning phase.

The benchmark in [The Notion of Regret](./regret) was a single fixed action. Here the benchmark policy may choose a different action in every state.

Modern methods attack this with the same optimism principle from [UCB1](./bandits-ucb-exp3), extended to MDPs. **UCRL-style** algorithms build confidence sets for the transition probabilities and plan optimistically -- just like UCB1 was optimistic about arm means, UCRL is optimistic about MDP dynamics. **PSRL-style** (posterior sampling RL) algorithms maintain a Bayesian posterior over MDPs, sample one, solve it, and follow that policy for a while.

## Algorithms for continuing tasks

**Relative value iteration** is the average-reward analog of value iteration. After each undiscounted update, subtract the updated value of a reference state from every state. This keeps the reference value fixed while preserving all value differences.

**Differential TD** and **differential Q-learning** replace the discount factor with a running estimate of average reward. The TD error becomes $r - \bar{r} + V(s') - V(s)$, where $\bar{r}$ estimates the average reward per step.

**R-learning** maintains separate estimates of the average reward and relative action-values, updating both as experience accumulates.

## Big Ideas

* A one-time startup delay disappears from the long-run mean but leaves a permanent mark on the discounted return.
* Two starting states can have equal gain and very different transient costs.

## What Comes Next

Return to the first decision of the course. Given several unfamiliar instruments, you have to spend observations learning which one to use. Now you can also ask how each choice changes the next state, which policy makes a fair comparison and whether speed or sustained throughput matters more.
