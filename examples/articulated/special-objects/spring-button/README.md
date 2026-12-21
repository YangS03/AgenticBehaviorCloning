# Spring button

![A spring-loaded button](images/rgb.jpg)

A button cap on a slide joint with 8 mm of travel. The joint's `stiffness` and `springref` bring it back.

The behaviour script detects presses with hysteresis: `pressed` is the current state and `presses` counts. The finger presses twice, so the run ends with `presses = 2`. As a Goal: `{"kind": "object_state", "subject": "presses", "lower": 2, "upper": 2}`.
