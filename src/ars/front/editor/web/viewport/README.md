# 3D view

This directory draws the scene, moves your camera, selects objects and shows handles. It sends no physics commands.

| File | Content |
|---|---|
| `viewport.mjs` | `createViewport`: Three.js scene, camera, selection, handles, navigation axes |
| `geometry.mjs` | `GeometryView`: meshes, shapes, cloth and cables from the loaded data |
| `cloth-shell.mjs` | Two faces and an edge for cloth with a thickness |
| `cameras.mjs` | Wireframes of the scene cameras |
| `gripper.mjs`, `articulation.mjs` | Handles for fingers and joints |
| `stream.mjs` | `StreamView`: pictures from a renderer of the worker |
| `history.mjs`, `grid.mjs` | Undo of the view, world grid |

- **Camera.** Perspective 45°, near 0.01 m, far 1000 m, Z up. Front looks from −Y, right from +X, top from +Z. Home frames all visible geometry.
- **View history.** 300 steps, for each page. A drag is one step; wheel movements within 250 ms are one step.
- **Geometry.** Poses come from the state of the worker. Shared geometry is never scaled in place; the scale is in the instance matrix.
- **Renderer of the worker.** The picture lies below a transparent WebGL layer. The browser still writes depth, so selection and handles work as before. The picture has at most 1280×720 pixels by default. The camera intrinsics match the frustum of Three.js.
- **`capture(under, maxSide=1280)`** returns a picture of the current view and the camera position. The agent panel uses it.
- **Scene cameras.** The wireframe is made from the intrinsics; its long side is 0.2 m. The local axes are right, down and forward. Selecting a camera does not switch the view to it.

Keys are in [INTERFACES](../INTERFACES.md#defaults-and-keys). `node tests/editor/grid-browser.mjs <output directory>` compares pictures of the grid.
