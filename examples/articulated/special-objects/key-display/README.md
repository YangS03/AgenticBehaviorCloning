# Key display

![A screen showing ABC after three key presses](images/rgb.jpg)

Three spring keys (A, B, C) type on a standing screen. The finger presses them in order and the screen shows ABC.

`writing.displays` in `scene.json` maps key joints to characters. A press counts when the joint passes `pressed` (−3 mm) for `debounce_s`, and the key re-arms at `released` (−1 mm). The text is drawn with strokes on the front face of the screen.

The Goal reads the same key events: `{"kind": "display_text", "subject": "screen", "text": "ABC"}`.
