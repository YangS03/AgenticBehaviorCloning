# Desk lamp

![A finger on the button of a lit desk lamp](images/rgb.jpg)

The button on the base is a spring slide joint. The behaviour script flips `lit` at each press and counts them in `presses`.

`look` maps `lit` to two looks: the bulb switches to an emissive material and the point light under the shade turns on. The finger presses three times, so the run ends with `lit = 1` and `presses = 3`.

Keep the emission of the bulb low. A very bright surface turns into white haze when `nyx_fast` denoises it at few samples.
