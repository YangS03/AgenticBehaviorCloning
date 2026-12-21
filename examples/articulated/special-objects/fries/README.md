# Frying basket

![A frying basket with fries](images/rgb.jpg)

The basket sits on a vertical slide with a spring. The finger holds the handle down, so the basket stays in the oil.

While the basket is below the oil line, the behaviour script sets `cooking = 1` and adds the time to `cooked`. `look` changes the fries from pale to golden to brown at 0.3 and 0.7, and shows the bubbles only while cooking. After the finger lets go, the basket rises; the run ends with `cooked` above 0.7 and `cooking = 0`.
