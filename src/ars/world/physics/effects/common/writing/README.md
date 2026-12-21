# Writing and absorbent surfaces (`effects/common/writing`)

A 2D canvas on a surface for writing with a pen and for soaking up liquid. It works with any engine and keeps exact volumes in integers.

- **Writing:** a rigid pen tip leaves ink where it touches paper or a rigid surface. Width and darkness depend on normal force, speed and tilt of the pen. The ink follows the paper when it is folded or crumpled.
- **Wetting:** films (`kind="film"`) do not absorb; paper and cloth (`kind="absorbent"`) do. Wet paper gets darker and softer, and ink spreads in it.

## Configuration and readings

- Scene field `writing` ([contract](../../../../../base/contracts/scene/writing.py)): `WritingSurface`, `WritingTool` (presets `ballpoint`, `marker`, `fountain`, `pencil`), `AbsorbentResponse` (presets `paper`, `tissue`, `film`), `TargetSpec`.
- `snapshot()['surface_canvas'][name]`: `total_ink`, `inked_fraction`, `stroke_length_m`, `target_iou`, `target_f1`, `target_recall`, `target_precision`, `wet_fraction`, `mean_wetness`, `absorbed_ml`, `evaporated_ml`, `bleed_spread`. The Goal `surface_canvas` uses the same values.
- Nyx and newton_warp draw the canvas. OVRTX cannot update textures and does not show it.

## Key display (`writing.displays`)

Connects key joints to a screen, for example a keypad.

| Field | Meaning |
|---|---|
| `name`, `target` | Name; screen body `<object>/<body>`, which must be a box |
| `keys` | `{"<object>/<key joint>": "A"}`; A-Z, 0-9, space, `-`, `BACKSPACE` or `SPACE` |
| `pressed`, `released` | Joint positions in m or rad; a key must return to `released` before it counts again |
| `face` | `+x`, `-x` and so on; default is the + side of the thinnest axis |
| `debounce_s` | Time a key must stay pressed (default 0.03 s) |
| `columns`, `max_chars`, `resolution`, `text_color`, `background`, `emission` | Layout and look; `emission` > 0 makes the screen glow in Nyx |

The reading is `{text, presses, events, held}`; events are `{step, key, char, text}`, at most 1024. The Goal `{"kind":"display_text","subject":name,"text":"ABC"}` checks the text. Example: [key-display](../../../../../../../examples/articulated/special-objects/key-display/README.md).

Tests: `tests/unit/test_writing.py`, `tests/unit/test_key_display.py`, `tests/integration/test_writing_cuda.py`, `tests/integration/test_key_display.py`.
