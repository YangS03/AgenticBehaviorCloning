# Pen cap

![A pen and its cap](images/rgb.jpg)

A pen stands in a holder with a free cap on it. The finger pushes the cap off from below the clip, lets it rest on the pen and then presses it on again.

The `fits` entry of the behaviour sidecar turns a weld constraint into a press fit:

- **Off:** the cap comes loose when the pull along the axis reaches `pull_force` (3 N).
- **On:** the cap locks when it is near its seat (within 2 mm and 0.1 rad) and is pressed on with `insert_force` (2 N).

`capped` tells whether the cap is on. `cap.attaches`, `cap.detaches`, `cap.insert_force_n` and `cap.pull_force_n` give the counts and the last forces. The run ends with `capped = 1` and one event of each kind.

The meshes come from [pen_model.py](pen_model.py) (Blender). The collision shapes in `pen.xml` are simple primitives.
