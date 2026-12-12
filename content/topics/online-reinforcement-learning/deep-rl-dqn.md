# Function Approximation and Deep Q-Learning

A cart balances a pole by moving left or right. Every moment brings a new combination of position, velocity, angle and angular velocity. If you have learned how to recover from a tilt of 0.10 radians, do you have to start over at 0.101?

A **deep Q-network** (DQN) estimates the return for every possible action using one network $Q(s,a;\theta)$. Nearby states share parameters, so experience in one state can help in another. Updating a prediction can also disturb many others.

## Predicting a value

A hidden layer needs a nonlinear response to capture interactions between angle and velocity. Look at the slopes in the plot below. Which functions flatten for large positive inputs? The softmax curve treats the whole grid as one vector of scores. A standard DQN leaves its output scores unnormalized because expected returns can be negative or greater than one.

[[simulation activation-functions]]

## Learning from a moving target

The Q-learning update combines the observed reward with a prediction about the next state. Use the same network on both sides and an update to today's prediction also changes tomorrow's target. In addition, consecutive frames can be nearly identical. Fitting the last few seconds of one trajectory may undo what the network learned on earlier ones.

These problems become especially important when you combine function approximation, bootstrapping and off-policy learning, the [deadly triad](./td-sarsa-qlearning).

A **target network** holds a separate copy of the weights $\theta^-$ fixed between periodic updates. For a transition from $s$ to $s'$ with reward $r$, train the current network toward

$$
y=\begin{cases}
r & \text{if the episode terminates},\\
r+\gamma\max_{a'}Q(s',a';\theta^-) & \text{otherwise}.
\end{cases}
$$

With $r=1$, $\gamma=0.9$ and a best next value of 4, the target is 4.6. If the pole has fallen and the episode is over, the target is just 1. Treat the target as constant when differentiating the loss.

## Reusing experience

A **replay buffer** stores recent transitions, including whether each led to a terminal state. Draw a random batch for each update. This reduces the tendency to learn from a string of nearly identical frames. Once the buffer fills, older experiences start dropping out.

Set **Training steps** to 300 and **Buffer size** to 50. Only transitions 251 through 300 remain. Select **Re-sample** with a batch of 8. Which steps change color? Now request 64. This demo draws without replacement, so you get only 50 distinct transitions and resampling cannot recover a single earlier one.

[[simulation replay-buffer-explorer]]

## Reading a learning curve

Compare the solid reward curves and the dotted loss curves separately. Loss is rescaled for display. In this illustration both replay and the target network change together. How would you isolate which one helps more?

[[simulation dqn-stability]]

For CartPole, each step balanced gives one more reward. Increase **Noise level** while watching the 20-episode moving average. One long episode can be lucky. Consecutive moving averages can also look deceptively consistent because they share 19 episodes.

[[simulation cartpole-learning-curves]]

These curves use simulated trends. To test a real implementation, compare all four combinations of replay and target networks at equal training budgets. Repeat each combination with independent random seeds and evaluate the resulting policies on fresh episodes.

## Big Ideas

* Shared weights let a value estimate generalize across nearby states. They also let updates interfere.
* A target network slows changes in the bootstrap target. Replay changes which experiences contribute to each step.
* Neither technique guarantees convergence. Check the policy's performance as well as the training loss.

## What Comes Next

What if the machine runs all day, with no episode boundary? [Online RL in Average-Reward and Discounted Settings](./average-reward-online-rl) compares the objectives you can use to judge a continuing controller.
