# Newton and Nyx tabletop

<img src="images/rgb.jpg" width="49%" alt="Tabletop with a lamp, metal balls, a cup, books and a plant"> <img src="images/franka-tabletop.jpg" width="49%" alt="Franka behind the same tabletop">

One tabletop with a lamp, metal balls, a cup, books and a plant, rendered with Newton and with Nyx. Nyx adds the environment light, the lamp and the materials. Newton draws its default light, so the pictures do not compare equal quality.

Nyx is supported here on Windows with an NVIDIA GPU. In PowerShell, in this directory:

```powershell
.\Start.ps1                                   # both renderers, two views
.\Start.ps1 -Backend newton                   # without Nyx; also with -Device cpu
.\Start.ps1 -Backend both -Width 1440 -Height 1020 -Spp 512
.\Start.ps1 -Backend nyx -Renderer fast -Width 1280 -Height 720 -Cameras 1 -Spp 16 -BenchmarkFrames 160
```

- `-Python <python.exe>` selects another environment. `.\Setup.ps1` creates one outside the checkout; it needs `uv` and downloads about 2.3 GB.
- Each run writes a new directory `runs/<time>-<id>/` under `%LOCALAPPDATA%\AgenticReal2Sim\renderer-tests`, or under `-OutputRoot`.
- `run.py --help` lists the options for light and noise: `--lamp-power`, `--hdr-power`, `--no-denoise` and `--hdri`.

| Output | Content |
|---|---|
| `hero-*.png`, `detail-*.png` | The two views, one file per renderer |
| `*-depth.npy` | Newton depth along the optical axis in metres; 0 means no hit |
| `comparison.png` | Newton on the left, Nyx on the right |
| `report.json` | Settings, checks and frame times |

## Tabletop with a Franka

```powershell
.\Start-Franka.ps1 [-Python <python.exe>] [-Port 18320] [-Eager]
```

This opens the tabletop in the editor with a Franka and movable objects. Choose Nyx in the viewport settings to see the materials. The environment needs `coacd` (`requirements-newton.txt`) to build the collision shapes.

Sources and licences are in [ATTRIBUTION.md](ATTRIBUTION.md).
