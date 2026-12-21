# Editor tests

The source of the editor is in `src/ars/front/editor/web`. This directory holds its tests.

## Unit tests

They need only Node.js:

```bash
node --test tests/editor/*.test.mjs
```

There is one file for each area, for example `interaction`, `checkpoint`, `loading`, `layout`, `timeline`, `gripper`, `articulation`, `stream` and `agent`. `build.test.mjs` checks that the bundle `app.js` matches its sources.

## Tests with a real page

These scripts open a running editor in a headless browser with [Playwright](https://playwright.dev). Start `ars editor` first. The target is the URL of the editor or the path of its `editor-ready.json`. Screenshots and logs go to the output directory, which must be outside the repository.

```bash
node tests/editor/browser.mjs http://127.0.0.1:8090 /tmp/editor-check
```

Set `ARS_PLAYWRIGHT_MODULE` if Playwright is not installed as a normal package; it takes a package name or a `file://` URL.

| Script | Arguments | Checks |
|---|---|---|
| `browser.mjs` | target, output | Page, commands and layout at several zoom levels |
| `load-browser.mjs` | target, output | Loading of the scene |
| `pointer-browser.mjs`, `rigid-browser.mjs` | target, output | Dragging a gizmo and a rigid body |
| `history-browser.mjs` | target, output | Undo and redo, reload, keys, static objects |
| `rejection-browser.mjs` | target | Recovery after a refused TCP target |
| `blocked-browser.mjs` | target, output, target height | The message for a blocked TCP |
| `gripper-browser.mjs` | target, output, TCP name (optional) | The gripper handle |
| `articulation-browser.mjs` | target, output | Joint handles, with `examples/dev/articulation-debug` |
| `multi-robots-browser.mjs` | target, screenshot path | The outliner with several robots |
| `stream-browser.mjs` | target, output, renderer id (optional) | Server renderers in the viewport |
| `durable-checkpoint-browser.mjs` | target, output | Timeline, restore and export of checkpoints |
| `view-history-browser.mjs` | none | Camera moves; needs no worker |

`load-system.py <work> <repo> --scene --device` installs ARS into a separate directory and tests start, cancel, reload and reset. `static-browser.mjs` tests an outdated way to move static objects; use `history-browser.mjs` instead.

If the worker runs on another machine, forward its port. Scripts that read files of the worker then use the command template in `ARS_REMOTE_READ`, for example `ssh <host> "cat {path}"`.
