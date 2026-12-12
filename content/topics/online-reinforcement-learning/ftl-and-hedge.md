# Follow the Leader and Hedge

## Follow the Leader

**Follow the Leader** (FTL) selects the action with the smallest cumulative loss so far.

$$
a_t \in \arg\min_{a \in \mathcal{A}} \sum_{s=1}^{t-1}\ell_s(a).
$$

Consider alternating loss vectors $(1,0)$ and $(0,1)$, breaking ties in favor of the first expert. FTL loses every round. For even $T$ each expert loses $T/2$, so FTL incurs regret $T/2$.

[[simulation ftl-instability]]

## Hedge

Setting: $N$ experts, full-information losses $\ell_t(i)\in[0,1]$.

You start with equal weights: $w_1(i)=1$ for every expert. Each round, you build a probability distribution from the weights:

$$
p_t(i)=\frac{w_t(i)}{\sum_j w_t(j)}.
$$

After observing all losses, update the weights.

$$
w_{t+1}(i)=w_t(i)\exp(-\eta \ell_t(i)).
$$

## Learning rate

Larger $\eta$ shifts weight faster toward the current leader. For a known horizon $T$, choose

$$
\eta \asymp \sqrt{\frac{\log N}{T}}.
$$

This gives the expected regret bound

$$
\mathbb E[R_T] = O(\sqrt{T\log N}).
$$

## Bounding regret

Track the sum of the weights.

$$
\Phi_t=\sum_i w_t(i).
$$

Initially $\Phi_1=N$. The best expert’s final weight bounds $\Phi_{T+1}$ from below. Hoeffding’s lemma bounds each $\log(\Phi_{t+1}/\Phi_t)$ from above by $-\eta\sum_i p_t(i)\ell_t(i)+\eta^2/8$. Summing gives $\mathbb E[R_T]\le \log(N)/\eta+\eta T/8$ for a fixed loss sequence.

[[simulation hedge-weights-regret]]

## Challenge

Hedge assumes you know the time horizon $T$ in advance to set $\eta \asymp \sqrt{(\log N)/T}$. Design a "doubling trick" variant that doesn't require knowing $T$: restart Hedge periodically with geometrically increasing horizon lengths. Show that the overall bound remains $O(\sqrt{T \log N})$ up to constants. How much regret does the doubling trick add?
