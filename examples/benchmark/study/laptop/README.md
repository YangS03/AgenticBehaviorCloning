# Laptop

The Sharpa Wave hand types ABC on a laptop keyboard. Only the final screen counts: exactly ABC, all keys released, for 0.5 s. Typing errors can be removed with Backspace.

Run `../venv-ars/bin/python examples/benchmark/study/run.py laptop --out result.json` to play the [expert](motion.json). `--motion motion-typo.json` plays a run that types a wrong letter and corrects it.

Each key is a slide joint, and the text follows its travel. Render with Nyx: OVRTX does not draw the changing screen texture.
