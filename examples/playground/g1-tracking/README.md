# G1 motion tracking

A Unitree G1 follows recorded whole-body motions. The task has the same specification as the G1 tracking task of mjlab and SuperMimic. The robot pack is `content/robots/humanoids/unitree-g1-mimic`.

```bash
../venv-ars/bin/python examples/playground/g1-tracking/train_ppo.py --motions '<dir>/*.npz' --out <run> --worlds 4096
../venv-ars/bin/python examples/playground/g1-tracking/train_mbrl.py --motions '<dir>/*.npz' --out <run> --worlds 4096
../venv-ars/bin/python examples/playground/g1-tracking/sim2sim.py eval --actor actor.pt --motions '<dir>/*.npz' --out eval.jsonl --device cuda:0
../venv-ars/bin/python examples/playground/g1-tracking/sim2sim.py parity --actor actor.pt --motions '<dir>/*.npz' --trace trace.pt --verbose
```

| Script | What it does |
|---|---|
| `train_ppo.py` | Trains with PPO |
| `train_mbrl.py` | Trains with model-based RL (`ars.app.learning.mbrl`) |
| `sim2sim.py eval` | Runs each motion from its first frame, without randomization, and reports the return, the failures and the tracking errors |
| `sim2sim.py parity` | Compares ARS with a trajectory recorded in mjlab, step by step |
| `make_pack.py` | Builds the robot pack from a G1 scene of mjlab: `../../../../venv-ars/bin/python -I make_pack.py <g1_mjlab.xml> <repo>` |

- `actor.pt` is an exported SuperMimic actor: `{state_dict, config}`.
- `tracking.json` names the robot pack, the anchor body (pelvis) and the 14 tracked bodies.
- Motions and weights are not included. The LAFAN1 motions retargeted to the G1 have the licence CC BY-NC-ND.
