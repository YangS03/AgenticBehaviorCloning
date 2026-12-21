# Table clock

![A clock with hands and a crown](images/rgb.jpg)

A script adds up the running time in `minutes`, and a position drive turns the minute hand. The hour hand follows through a 1:12 gear (`type: gear`), and `hours_shown` reads it back.

The crown on top is a spring button that starts and stops the clock (`running`, `presses`). The demo runs 20 minutes per second and presses the crown twice; it ends with `presses = 2` and `running = 1`.
