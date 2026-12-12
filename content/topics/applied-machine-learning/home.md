# Applied Machine Learning

You hang weights from a spring and measure how far it stretches. Sixty readings form a narrow band. One more lands far above it. Should a single measurement change your estimate of the spring constant?

In the plot below, set the outlier count to one and increase its strength. Each line sees exactly the same readings. The lines disagree because each fit puts a different price on a large error.

## Why This Topic Matters

* A faulty sensor can pull a calibration curve away from dozens of good measurements.
* A model that fits one run beautifully can fail on the next. Holding back whole runs lets you test that risk.
* A repeatable outlier might be your first hint that the spring has left its elastic range.
