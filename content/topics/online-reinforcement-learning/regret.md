# The Notion of Regret

With 210 mistakes in 1,000 forecasts against the best expert’s 180, **external regret** is 30, or 0.03 per forecast. A no-regret strategy drives average regret toward zero.

External regret compares your sequence to a single fixed action. **Internal regret** asks how much you could gain by replacing one particular action each time you used it. **Swap regret** allows a replacement rule for every action at once.

## The formal definition

Here's how we write external regret over $T$ rounds:

$$
R_T = \sum_{t=1}^{T} \ell_t(a_t) - \min_{a \in \mathcal{A}} \sum_{t=1}^{T} \ell_t(a).
$$

The first sum is your cumulative loss -- every bad call you made. The second term is the cumulative loss of the single best action in hindsight. The difference is regret: how much worse you did than the best fixed strategy, looking back with perfect knowledge.

On a graph of cumulative losses, $R_T$ is the signed vertical difference at round $T$. A learner that switches actions can outperform every fixed action, giving negative regret.

[[simulation regret-growth-comparison]]

## Sublinear regret

**Sublinear regret** means $R_T=o(T)$, so the average excess loss $R_T/T$ tends to zero.

Adversarial guarantees can allow dependence on past rounds. The loss vector must be fixed before the learner reveals the current random draw.

## Variants of regret

**Expected regret**, $\mathbb{E}[R_T]$, averages over randomness in your algorithm. Most common in stochastic settings.

**High-probability regret** holds with probability at least $1-\delta$. You pay a small log factor in $1/\delta$, but you get a guarantee that works on any single run, not just on average.

**Pseudo-regret** shows up in stochastic bandits. Instead of comparing against the best arm's *realized* loss sequence, you compare against its *expected* loss. Slightly weaker benchmark, but often easier to analyze.

## Adversarial vs stochastic: two different worlds

In **stochastic bandits**, losses come from fixed distributions. You're pulling slot-machine levers, each with a true average payout that doesn't change. The difficulty is that you don't know these averages.

In **adversarial online learning**, the losses can be anything. An adversary picks them, possibly after seeing your strategy. No distributional assumptions at all. Harder setting, weaker guarantees -- but more robust.

For $2\le K\le T$ actions with losses in $[0,1]$, minimax expected regret scales as $\sqrt{T\log K}$ with full feedback and $\sqrt{KT}$ with bandit feedback.

## Practical examples

Think of a portfolio manager who invests in stocks every day. At year's end, she compares her cumulative return to the single best stock she could have held all year. Her regret is the difference. A no-regret strategy guarantees she's not much worse than that best-in-hindsight stock, even though she couldn't predict the market.

Or think of an email system routing messages to folders using a set of rules (experts). After a year, you compare accuracy to the single best rule. Regret measures the gap, and a good algorithm makes it vanishingly small.
