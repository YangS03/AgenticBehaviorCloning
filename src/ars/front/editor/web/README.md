# The editor page

This directory contains the web page of the [editor](../README.md): the 3D view, the controls for robots and objects, the scene list, the properties and the timeline. The page never computes physics.

## Start

```powershell
.\tools\scripts_win\Start-Editor.ps1 -Scene tests/fixtures/drop.json -Device cpu -Port 8090
```

```bash
./tools/scripts_linux/editor.sh tests/fixtures/drop.json --device cuda:0 --port 8090
```

Open the URL that the terminal prints (`http://127.0.0.1:<port>/`). Ctrl+C closes the server and its worker.

- The launcher runs a copy of the current checkout, including changes that are not committed. Start again after a code change.
- Options, output directories and the Python environment: [launch tools](../../../../../tools/launch/README.md).
- `--checkpoints` allows undo of physics. On the CPU it also needs `--eager`.
- After a change of the page source run `node tools/build.mjs` to build `app.js`. Do not edit generated files; see [tools](tools/README.md).

## Use

1. **Control.** Click to take control when the geometry has loaded. Only one page can control the simulation; the others watch.
2. **Camera.** Middle mouse button rotates, Shift + middle button pans, the wheel zooms. `[` and `]` undo and redo your view.
3. **Move a target.** Select a robot TCP, a body, a particle region or a static object. Drag the handle or type numbers. While the simulation is paused, a change is a draft until you press Enter or "Apply". While it runs, the target follows the mouse. Esc ends the drag.
4. **Units.** Positions in metres, angles in degrees (XYZ order).
5. **Gripper.** Select a TCP with a gripper and press S. Drag a finger handle to open or close it. "Force reset" helps when a finger is stuck.
6. **Play.** Space starts and pauses. You can step once or N steps. The status line shows time and step.
7. **Undo.** Ctrl+Z undoes control inputs. With checkpoints it restores the whole scene to the start of the last operation; there is no redo then. The timeline shows the checkpoints; double-click one to restore it.
8. **Renderer.** The "Renderer" menu switches from the browser view to a renderer of the worker, such as Newton Warp or Nyx. The browser view returns if the renderer cannot draw the scene. The first picture may take a while.
9. **Commands.** Ctrl+K opens the command palette.

The properties show three values for a target: `actual` (measured), `accepted` (last command) and `draft`. The page tells you if a TCP is blocked by an object or out of reach.

## Source

| Path | Content |
|---|---|
| `main.mjs` | Connects state, view and commands |
| [interaction](interaction/README.md), [targets](interaction/targets/README.md) | Selected targets, drags, drafts |
| [transport](transport/README.md) | Requests, retries, loading of geometry |
| [viewport](viewport/README.md) | 3D view, selection, handles, camera |
| [ui](ui/README.md), [theme](theme/README.md), [icons](assets/icons/README.md) | Panels, colours, icons |
| [tools](tools/README.md), [tests](../../../../../tests/editor/README.md) | Build and tests |

The controller does not depend on the DOM, on Three.js or on a physics engine. Messages and data formats are in [INTERFACES](INTERFACES.md); the design rules are in the [frontend specification](../../../../../docs/specs/frontend.md).

## Limits

- The page shows only what the worker reports as supported.
- Views of the server renderer are for display. They are not calibrated camera images and may be one frame late.
- An object of particles can be held only at regions that the scene declares.
