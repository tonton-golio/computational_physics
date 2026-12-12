# Feedback Loops in Biological Systems

When a gene product changes its own [transcription rate](./transcriptional-regulation), the resulting feedback can stabilize a concentration or create multiple steady states.

## Negative autoregulation: the thermostat

Suppose a transcription factor $X$ represses its own promoter:

$$
\frac{dX}{dt}=\frac{\beta}{1+(X/K)^n}-\gamma X.
$$

*Production slows as $X$ rises, while the loss rate grows.* If the concentration drifts above its equilibrium, both effects pull it back down. How fast?

Write the production rate as $f(X)$ and let $X_*$ be a steady state. A small displacement $u=X-X_*$ changes production by approximately $f'(X_*)u$ and loss by $\gamma u$. Subtract the two changes.

$$
\dot u\approx [f'(X_*)-\gamma]u.
$$

For a decreasing production curve, $f'(X_*)<0$. A small perturbation therefore decays faster than it would with constant production and the same loss rate.

## Finding the steady state graphically

Each crossing of the production curve and the loss line is an equilibrium. The slope test above tells you whether a small displacement returns or grows. If the slopes match, you need to inspect the curves on either side.

In the two plots below, set the Hill coefficient to 4 and the degradation rate to 0.5. Both production curves pass through $(1,0.5)$. On each side of that crossing, which curve lies above the loss line? The same concentration can be stable in one model and unstable in the other.

[[simulation steady-state-regulation]]

## Positive feedback and bistability

Now suppose the TF *activates* its own production:

$$
\frac{dX}{dt} = \frac{\beta (X/K)^n}{1 + (X/K)^n} + \beta_0 - \gamma X,
$$

where $\beta_0$ is a small basal leak.

For sufficiently cooperative activation ($n \geq 2$), the S-shaped production curve can cross the degradation line at **three points**: two stable (low and high expression) and one unstable in between. This is **bistability**.

In the next graph, leave $\beta=5$, $\beta_0=0.1$ and $\gamma=1$. Compare $n=1$ with $n=4$. For each crossing, move slightly to the right in your head. A negative net rate brings you back. A positive rate takes you farther away.

[[simulation production-degradation-crossings]]

Now follow those equilibria as $\gamma$ changes. Each vertical slice of the **bifurcation diagram** shows the steady states available at one parameter value. With $n=4$, move from $\gamma=1$ to $\gamma=4$. Look for the point where a stable and an unstable branch meet and disappear.

[[simulation bifurcation-diagram]]

The diagram shows possible states. To predict **hysteresis**, imagine a trajectory following a stable branch as the parameter changes slowly. After that branch ends, the trajectory moves toward another stable state. Reversing the sweep can leave it on this second branch even when the first becomes available again.

## The genetic toggle switch

Gardner, Cantor, and Collins (2000) built a synthetic bistable circuit from two mutually repressing genes:

$$
\frac{dU}{dt} = \frac{\alpha_1}{1 + V^n} - U, \qquad \frac{dV}{dt} = \frac{\alpha_2}{1 + U^n} - V.
$$

> *Gene $U$ represses $V$, and $V$ represses $U$. It's a molecular arm-wrestling match. One wins, the loser stays repressed.*

Set each derivative to zero. The resulting curves are **nullclines**. At a crossing both variables stand still. Depending on the parameters, the curves can cross three times, with a saddle separating the two stable states.

### Reading a phase portrait

Practice the same construction on the predator–prey system below. Here $x$ counts prey and $y$ counts predators.

$$
\dot x=x(\alpha-\beta y),\qquad \dot y=y(\delta x-\gamma).
$$

For positive populations the nullclines are $y=\alpha/\beta$ and $x=\gamma/\delta$. The defaults put their crossing at $(20,10)$. Double prey growth from 1 to 2. Predict which line moves and check the new intersection.

[[simulation phase-plane-portrait]]

Notice how trajectories circle the crossing. An equilibrium in two dimensions can have nearby paths that neither approach it nor move away.

## Oscillations: the repressilator

Elowitz and Leibler (2000) built a biological clock from three genes in a ring of repression: $A$ represses $B$, $B$ represses $C$, $C$ represses $A$.

$$
\frac{dm_i}{dt} = \frac{\alpha}{1 + p_j^n} + \alpha_0 - m_i, \qquad \frac{dp_i}{dt} = \beta(m_i - p_i),
$$

where $j$ is the upstream repressor of gene $i$.

An increase in $A$ lowers $B$, which lets $C$ rise. Rising $C$ pushes $A$ down. The loop gives negative feedback, and each stage takes time. Whether a disturbance dies away or repeats depends on how strongly and how quickly each stage responds.

Follow the peaks of one trace across the chart. Are successive peaks shrinking, growing or nearly equal in height? Look for a consistent time lag between the three traces.

[[simulation repressilator]]

## Biological examples

Three vivid stories show these motifs in nature:

* **Competence in *B. subtilis***: positive feedback on *comK* creates a bistable switch -- a rare fraction of cells stochastically flip into competence to grab DNA from the environment.
* **Lambda phage**: mutual repression between CI and Cro creates a toggle -- kill the cell or hide in its genome.
* **p53-Mdm2**: negative feedback generates oscillatory pulses after DNA damage -- the cell "thinks it over" before deciding to die.

## Big Ideas

* For a single variable, the slope of net production at a crossing predicts the fate of small disturbances when the slope is nonzero.
* Two stable states at the same parameter value give the system a way to retain a memory of its past.
* The sign of a feedback loop alone cannot tell you whether it will oscillate.

## What Comes Next

In [signal transduction](./signal-transduction), a sustained input can cause a brief response that fades even while the input stays high. How can feedback restore the original activity?

## Check Your Understanding

1. If production and loss are equal at a crossing, what else do you need to know to predict stability?
2. How can two trajectories end at different steady levels under identical equations?
3. Why might the first few peaks of a damped oscillation fool you into thinking the system is periodic?

## Challenge

Compare $\dot X=10/(1+X^2)-X$ and $\dot X=2-X$, both starting from zero. Verify that both have equilibrium $X=2$. Use the slope test to predict how quickly the last part of the gap closes. Check numerically and halve the time step to see whether your estimate holds up.
