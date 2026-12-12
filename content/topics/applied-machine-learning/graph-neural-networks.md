# Graph Neural Networks

Two molecules can have the same chemical formula and very different properties. In ethanol the oxygen bonds to a carbon and a hydrogen. In dimethyl ether it sits between two carbons. How could a computer tell them apart if you gave it only a list of atoms?

## From atoms to a graph

Represent each atom by a node and each bond by an edge. A node carries a vector of **features** such as its atomic number and charge. An edge can carry a bond order or a distance. Now the two oxygens differ as soon as you look at their neighbors.

A **graph neural network** (GNN) lets each node build up a description of its surroundings. The vector it learns for a node is called its **embedding**. You can apply the same idea to a mesh by connecting adjacent vertices and using temperature or displacement as a feature.

## One step of message passing

At layer $l$, let $h_v^{(l)}$ be the vector at node $v$. Each neighbor $u$ sends a message computed by a function $\phi$ that can also use information $e_{uv}$ about their edge. Combine the incoming messages with a sum, mean or componentwise maximum.

$$
m_v^{(l+1)}=\bigoplus_{u\in\mathcal N(v)}\phi^{(l)}(h_v^{(l)},h_u^{(l)},e_{uv}).
$$

A second function $\psi$ combines that result with the node's old state.

$$
h_v^{(l+1)}=\psi^{(l)}(h_v^{(l)},m_v^{(l+1)}).
$$

Every node reads the **same old layer** before anyone writes the new one. This matters when you implement the algorithm. Updating nodes in place could let a signal travel several edges in a single step, depending on which node you visited first.

## Predict a node's next color

In this experiment, three numbers set each node's color. Each neighbor sends its current vector unchanged. The update takes half the old vector and half the combined message, then clips each component to $[0,1]$. These rules are fixed so you can check each operation by hand.

Choose **Star graph**, set **Aggregation** to **Mean** and inspect **A**. Its only neighbor is Center. The first coordinates start near 0.954 and 0.674. Predict the result of one step.

$$
h_{A,1}^{(1)}\approx \frac{0.954+0.674}{2}=0.814.
$$

[[simulation aml-graph-message-passing]]

Press **Step** once. Check the message that A actually received against the new value at Center. Why are they different? Now reset and try **Sum**. The first update at A stays the same because it has just one neighbor. Center has six. Look for components that hit the clipping limit.

## How a graph convolution weights neighbors

A common graph convolutional network (GCN) uses a different weighting rule. Put a 1 in $A_{ij}$ for each connected pair, then add a self-loop at every node with $\tilde A=A+I$. Let $\tilde D$ be the diagonal matrix of row sums of $\tilde A$. If each row of $H$ holds one node vector, a layer can compute

$$
H^{(l+1)}=\sigma\left(\tilde D^{-1/2}\tilde A\tilde D^{-1/2} H^{(l)} W^{(l)}\right).
$$

Read the two degree factors together. An edge from $j$ to $i$ has weight $1/\sqrt{\tilde d_i\tilde d_j}$. On the star, Center has degree 7 including itself and each leaf has degree 2. A leaf weights its own vector by $1/2$ and Center's by $1/\sqrt{14}$. Those weights need not sum to one. The learned matrix $W$ mixes feature channels and $\sigma$ applies a nonlinearity.

## How far does information travel?

After one layer the oxygen knows its immediate neighbors. After two it can use information about their neighbors. More layers let you see farther, but averaging can also erase differences.

Return to **Mean** on the star. Two leaves A and B receive identical messages from Center. Subtract their updates and the shared message cancels.

$$
h_A^{(l+1)}-h_B^{(l+1)}=\tfrac12\left(h_A^{(l)}-h_B^{(l)}\right).
$$

After four steps their distance is $1/16$ of its initial value. Compare that prediction with the **mean distance** below the graph. That readout includes every pair, including pairs involving Center. When node vectors become too similar for the task, the network suffers from **oversmoothing**.

## Challenge

Draw a triangle with one extra node attached to a corner. Assign the four nodes scalar features 0, 1, 2 and 3. Use the mean update above for two steps, omitting clipping. Relabel the nodes and carry each feature along with its node. Check that the outputs follow the same permutation and that their sum stays unchanged under relabeling. Does the sum also stay constant from one layer to the next? Explain what the unequal degrees do.
