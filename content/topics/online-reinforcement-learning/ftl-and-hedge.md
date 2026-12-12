# Follow the Leader and Hedge

Two forecasters take turns being right. You can inspect both forecasts after every round. Can you still get every prediction wrong?

## Follow the Leader

**Follow the Leader** (FTL) selects the action with the smallest cumulative loss so far.

$$
a_t \in \arg\min_{a \in \mathcal{A}} \sum_{s=1}^{t-1}\ell_s(a).
$$

Consider alternating loss vectors $(1,0)$ and $(0,1)$, breaking ties in favor of the first expert. FTL loses every round. For even $T$ each expert loses $T/2$, so FTL incurs regret $T/2$.

[[simulation ftl-instability]]

## Hedge

**Hedge** samples an expert each round, giving more weight to experts with smaller cumulative losses. It needs the losses $\ell_t(i)\in[0,1]$ of all $N$ experts after each round.

You start with equal weights: $w_1(i)=1$ for every expert. Each round, you build a probability distribution from the weights:

$$
p_t(i)=\frac{w_t(i)}{\sum_j w_t(j)}.
$$

After observing all losses, update the weights.

$$
w_{t+1}(i)=w_t(i)\exp(-\eta \ell_t(i)).
$$

## What happens on alternating losses?

At the start of each pair the weights are tied, so expected loss on the first round is $1/2$. The first expert's weight then shrinks by $e^{-\eta}$. On the second round, the probability of choosing the losing second expert is $1/(1+e^{-\eta})$. After that loss the weights tie again.

Set $\eta=0.2$ as in the plot above. Each pair costs about $0.5+0.55=1.05$ in expectation. After 100 pairs that's about 105, just five more than either fixed expert. Follow the Leader paid 200. But if you keep this rate forever, those extra five losses per 100 pairs still add up linearly.

## Choosing a learning rate

How can you avoid both sticking with bad advice and reacting too strongly to a single loss? Track the total weight $\Phi_t=\sum_i w_t(i)$. If the best expert suffers cumulative loss $L_*$, its final weight alone gives $\Phi_{T+1}\ge e^{-\eta L_*}$.

On each round, the ratio of successive totals is the weighted mean of $e^{-\eta\ell_t(i)}$. For a loss between zero and one, a bound called Hoeffding's lemma gives

$$
\log\frac{\Phi_{t+1}}{\Phi_t}
\le -\eta\sum_i p_t(i)\ell_t(i)+\frac{\eta^2}{8}.
$$

Add the log ratios and all intermediate totals cancel. Since $\Phi_1=N$, for a fixed loss sequence we get

$$
-\eta L_*-\log N
\le -\eta\,\mathbb E[L_{\rm learner}]+\frac{\eta^2 T}{8}.
$$

Rearranging gives $\mathbb E[R_T]\le\log(N)/\eta+\eta T/8$. The first term penalizes slow adaptation and the second penalizes overreaction. Set the terms equal to obtain $\eta=\sqrt{8\log(N)/T}$, giving a bound of $\sqrt{T\log(N)/2}$.

For the four experts and 220 rounds below, that rate is about 0.22. Compare **Learning rate eta** of 0.20 with 0.05 and 1.00. The probability curves are multiplied by ten, so a height of 8 means 80%. Which rate concentrates fastest? A worst-case bound needn't pick the best rate for this particular sequence.

[[simulation hedge-weights-regret]]

## Big Ideas

* A small change in cumulative loss can flip a hard decision. Hedge changes the odds gradually.
* The learning rate that balances the two terms in the bound gets smaller as the horizon grows.

## What Comes Next

How do you update the experts you didn't follow if you never see their losses? [Stochastic and Adversarial Bandits](./bandits-ucb-exp3) takes away that feedback.
