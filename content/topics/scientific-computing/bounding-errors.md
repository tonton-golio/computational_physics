# Bounding Errors

Binary arithmetic represents $1/2$ exactly and rounds $1/3$. Separate this rounding error from discretization error and measurement noise.

Conditioning describes how sensitive the exact answer is to the input. Stability describes how the algorithm handles errors during the computation.

## Sources of Error

**Sources of approximation** include:
* Modelling (simplifications of the physical system)
* Empirical measurements
* Previous computations
* Truncation/discretization
* Rounding

If the true value is $y$, the **signed error** is $\hat y-y$. Its magnitude $|\hat y-y|$ is the **absolute error**. Divide by $|y|$ to get the **relative error** when $y\ne0$.

To separate the sources of signed error, imagine an exact calculation with your imperfect data. Add and subtract that result, $f(\hat x)$.

$$
\begin{align*}
\text{total error} &= \hat{f}(\hat{x})-f(x)\\
&= \left(\hat{f}(\hat{x})-f(\hat{x})\right) &+&\left(f(\hat{x})-f(x)\right)\\
&= \text{computational error} &+& \text{propagated data error}\\
E_\text{tot} &= E_\text{comp} &+& E_\text{data}
\end{align*}
$$

*In plain English: the total error is the sum of (a) mistakes the algorithm makes and (b) mistakes already baked into the input data.*

Can these two cancel each other out? Sure, sometimes. But counting on that is like hoping two wrongs make a right — occasionally true, terrible strategy.

## Truncation Error vs Rounding Error

**Truncation error** comes from stopping a series after a few terms or approximating a derivative with finite differences. Leaving friction out of the equations is a separate choice about the physical model.

**Rounding error** comes from working on a finite machine — accumulated rounding from finite arithmetic.

**Forward vs. backward error**: Forward error asks "How wrong is my answer?" Backward error asks "What slightly different question did I actually solve perfectly?" Both are useful lenses.

## Sensitivity, Conditioning, and Floating Point

Imagine measuring the width of a narrow gap by subtracting two lengths. If the readings are 100.01 cm and 100.00 cm, an error of just 0.01 cm in the first can double your answer. Even exact arithmetic would give you the wrong gap.

For a small change $\Delta x$, a smooth function changes by about $f'(x)\Delta x$. Divide by $f(x)$ and factor out the relative input error. When both $x$ and $f(x)$ are nonzero,

$$
\left|\frac{\Delta y}{y}\right| \approx
\underbrace{\left|\frac{x f'(x)}{f(x)}\right|}_{\kappa(x)}
\left|\frac{\Delta x}{x}\right|.
$$

*The relative condition number $\kappa$ tells you how strongly a small input error affects the result.* For the gap, hold the second reading fixed and use $f(x)=x-100$. At $x=100.01$, the amplification is $10{,}001$.

**Floating point**: 32-bit floats use 1 sign bit, 8 exponent bits, and 23 mantissa bits. Machine epsilon: $\epsilon \approx 2^{-23} \approx 1.2 \times 10^{-7}$ for single precision.

## Example: Finite Difference Error Trade-off

$$ f'(x) \approx \frac{f(x+h) - f(x)}{h} \equiv \hat{f'}(x) $$

*Estimate the slope by looking at two nearby points. Rise over run.*

Taylor expand:
$$ f(x+h) = f(x) + h f'(x) + \frac{h^2}{2} f''(\theta), \qquad \lvert \theta - x \rvert \leq h $$

So the truncation error is:
$$ E_\text{trunc} \leq \frac{M}{2} h \quad \sim O(h) $$
where $M \equiv \sup_{|\theta - x| \leq h} \lvert f''(\theta) \rvert$.

*Truncation error shrinks as h gets smaller. Good.*

Assume each function evaluation has absolute error at most $\epsilon$ and ignore rounding in the remaining arithmetic. Subtraction and division by $h>0$ then give the following bound.
$$ E_\text{round} \leq \frac{2\epsilon}{h} \quad \sim O\left(\frac{1}{h}\right) $$

Two forces pulling in opposite directions. There's a sweet spot:

$$ |E_\text{comp}| \leq \frac{M}{2} h + \frac{2\epsilon}{h} $$

Differentiate and set to zero:
$$ h_\text{optimal} = 2 \sqrt{\frac{\epsilon}{M}} $$

Select $\sin x$ at $x=1$ and compare the solid forward and centered curves. The centered estimate uses $x+h$ and $x-h$. Subtracting their Taylor expansions cancels the even powers of $h$, leaving an error of order $h^2$ after division by $2h$.

Raise **Model error** $\epsilon$ from $10^{-16}$ to $10^{-12}$. The formula predicts a hundredfold increase in the best forward step. Check the readout. The slider changes the dashed error estimates while the solid curves still use your browser's actual arithmetic.

[[simulation error-vs-h]]

## Propagated Data Error

The problem can either expand or contract the error from your data. Understanding which is critical.

Signed forward data error = $f(\hat{x}) - f(x) \equiv \Delta y$

Relative forward data error = $\frac{\Delta y}{y} = \frac{f(\hat{x}) - f(x)}{f(x)}$

Here's an example that'll mess with your intuition. Consider $f(x) = x^{\frac{1}{10}}$. Taylor expand $(x + \Delta x)^{1/10}$ and you find:
$$ \Delta y / y = \frac{1}{10} \Delta{x} /x + O\left((\Delta x / x)^2\right)$$

The leading factor of $1/10$ means the relative error *shrinks*. Start with 3 correct digits, end up with 4. Are we creating information out of nowhere?

Here's the rubber-band analogy: imagine stretching a rubber band between two marks on a ruler. Now compress it to one-tenth its length. The marks get closer together — the uncertainty shrinks. But you haven't created information; you've just compressed the range. Go the other way (stretch to 10x), and the uncertainty blows up. No free lunch, just redistribution.

For $f(x)=x^n$ with $x>0$, substitution gives $\kappa=|n|$. Squaring roughly doubles small relative errors, and taking a square root roughly halves them. Both statements concern the sensitivity of the exact result. Rounding the answer adds another error.

---

## Questions

1. A function $f(x) = x^{10}$ is applied to an input with a 0.1% relative error. Roughly what relative error do you expect in the output, and why?
2. You decrease the step size $h$ in a finite-difference derivative estimate and the error starts *increasing*. What's happening?
3. Two errors cancel in a particular computation, giving a surprisingly accurate answer. Should you be relieved or suspicious?

## Challenge

Write a program that computes the condition number of $f(x) = x^n$ for $n = -10, -5, -2, -1, 0, 1, 2, 5, 10$. Then pick a single input $x$ with a known relative error of $10^{-4}$ and, for each $n$, predict the output relative error from the condition number alone. Compare your prediction against the actual error computed numerically. Increase the input error to $10^{-2}$. When does the linear approximation start to miss?
