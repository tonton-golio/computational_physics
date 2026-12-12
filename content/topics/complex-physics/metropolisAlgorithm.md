# Metropolis Algorithm

With 100 Ising spins there are $2^{100}$ configurations. Metropolis sampling estimates equilibrium averages without summing over them all.

## Key results

* The Metropolis algorithm converts the impossible task of summing $2^N$ states into a random walk through configuration space -- you never need to know $Z$, only energy differences.
* Detailed balance matches the two-way traffic between states in equilibrium. Rare states can have a much higher probability of leaving on each visit.
* At each step, a spin "decides" whether to flip based on energy change and temperature -- the same competition between order and randomness that governs every real phase transition.

## Ising Model

The Ising model assigns each lattice site a spin pointing up ($s_i = +1$) or down ($s_i = -1$). The energy is
$$
    \mathcal{H}
    =
    -J \sum_{\langle i j \rangle} s_i s_j - h \sum_i s_i.
$$
Here $\langle i j \rangle$ means we sum over nearest-neighbor pairs, $J > 0$ rewards neighboring spins for pointing the same way, and $h$ is an external magnetic field.

Think of it like peer pressure: every spin wants to agree with its neighbors (when $J > 0$). The magnetization is simply $m = \frac{1}{N} \sum_{i=1}^N s_i$.

Ising solved the 1D case exactly (no phase transition -- we'll see why in the Transfer Matrix section). Lars Onsager solved the 2D case in a celebrated tour de force. The 3D Ising model remains unsolved analytically. That's why we need computers.

## Monte Carlo Method

*Monte Carlo is a district of Monaco famous for its casinos. Nicholas Metropolis suggested the name -- sampling random numbers to solve physics problems felt a lot like gambling.*

The idea: estimate thermal averages without summing over all states. The statistical mechanical average of an observable $A$ is
$$
    \langle A \rangle
    =
    \frac{\sum_i A_i \exp(-\beta E_i)}{\sum_i \exp(-\beta E_i)}.
$$

If you can generate a sequence of states where state $i$ appears with probability $P_i \propto e^{-\beta E_i}$, then you just take a sample average:
$$
    \langle A \rangle
    \approx
    \frac{1}{M} \sum_{k=1}^{M} A(s^{(k)}).
$$

That's all Monte Carlo does: replace an impossible sum with a sample average.

## Detailed Balance

The Metropolis algorithm needs a rule for hopping between states. The key constraint is **detailed balance**: the flow between *every pair* of states must individually balance.
$$
    w_{ij}P_j = w_{ji}P_i.
$$

No net current between any two states. No loops. It's like a bar where every pair of tables must exchange customers at the same rate in both directions -- if two people per minute walk from table A to table B, then two per minute must walk back. If this holds for every pair, the bar is in equilibrium even though people are still moving around.

## Metropolis-Hastings Algorithm

Combine detailed balance with the Boltzmann distribution. In equilibrium, $P_i \propto e^{-\beta E_i}$, so
$$
    \frac{w_{ij}}{w_{ji}}
    =
    \frac{P_i}{P_j}
    =
    \exp\left(-\beta \Delta E_{ij}\right).
$$

The Metropolis algorithm turns this into a dead-simple recipe:

1. **Propose** a random move (e.g., flip a random spin).
2. **Calculate** the energy difference $\Delta E$.
3. **Accept** every move with $\Delta E \leq 0$, including moves that leave the energy unchanged.
4. **If** $\Delta E > 0$ (move raises energy): accept with probability $e^{-\beta \Delta E}$. Draw $r \in [0,1]$; if $r < e^{-\beta \Delta E}$, accept. Otherwise keep the old state.

For symmetric proposals the acceptance rule satisfies detailed balance with the Boltzmann distribution. Convergence from arbitrary initial states also requires an irreducible, aperiodic chain on the finite state space.

## What counts as a sample?

Suppose a spin agrees with all four neighbors at zero field. Flipping it changes each bond energy from $-J$ to $+J$, so the total cost is $8J$. At $\beta J=0.5$ the chance of accepting that move is $e^{-4}\approx0.018$. At a boundary with two neighbors of each sign, the cost is zero and the flip always succeeds.

A rejected proposal still occupies a step. If you record only successful moves, you undercount the time spent in low-energy configurations. Record every step, then allow for the fact that consecutive samples share nearly all their spins.

In the [phase transitions experiment](./phaseTransitions), compare the energy trace with the spin snapshots. Can you spot a region whose boundary keeps moving while its interior barely changes?

## Questions

1. The Metropolis algorithm always accepts moves that lower energy, but only sometimes accepts moves that raise it. Why is it essential to sometimes accept uphill moves -- what goes wrong if you never do?
2. At high temperature the simulation looks like random noise, but at low temperature almost all spins align. Why does the system "choose" one direction rather than staying at zero magnetization?

## Challenge

The Metropolis algorithm requires computing $\Delta E$ when a single spin flips. Show that for the 2D nearest-neighbor Ising model, $\Delta E$ depends only on the four neighboring spins, not on the entire lattice. Use this to estimate how many floating-point operations per second a simple Metropolis implementation can perform on a modern CPU. How long would it take to simulate $10^9$ spin-flip attempts on a $100 \times 100$ lattice?
