# Build tools of the page

| Tool | Use |
|---|---|
| `build.mjs` | Run `node tools/build.mjs` in `src/ars/front/editor/web`. It joins `main.mjs` and its modules into `app.js`. `--check` only reports whether `app.js` is up to date. It needs nothing but Node |
| `validate-load.py` | Measures the loading of large scenes: `<python> tools/validate-load.py <work> <repo> --profile full\|flex\|scale\|export\|final`. It needs prepared environments under `<work>/envs` |

- Build `app.js` again after every change of the source. Neither the launcher nor the wheel does it for you.
- `build.mjs` supports only the import and export forms that are used here.
- The server delivers only `index.html`, `app.js`, `style.css`, the Three.js files in `vendor/` and the scene resources.
