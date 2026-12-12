# Scientific Computing

You have two photos of a moving ball. Divide the distance it travels by the time between frames and you get its average speed. Would taking the photos closer together always give you a better estimate of its speed at one instant?

Eventually the ball barely moves a pixel. In the plot below, follow the forward difference curve from right to left. At first a smaller step helps. Then the computer struggles to tell two rounded numbers apart.

## Why This Topic Matters

* A smaller time step can stop a simulated wave from growing on its own.
* Two nearly identical measurements can leave a fitted parameter wildly uncertain.
* Sampling a vibration too slowly can make a fast oscillation look slow.
