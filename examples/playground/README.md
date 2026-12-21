# Playground

Reinforcement learning (RL) tasks and scripted experts, and a launcher to try scenes by hand. For the other examples see the [index](../README.md).

## Entries

All of them need Linux and most need CUDA. They write their output outside the checkout.

| Entry | Content |
| --- | --- |
| [rl-reach](rl-reach/README.md) | The smallest RL task: a Panda moves its hand to a target. Start here |
| [reset-sets](reset-sets/README.md) | Build start states from a recorded trajectory |
| [sgs-gear](sgs-gear/README.md) | A UR5e turns a gear over and puts it on its shaft |
| [sgs-rod](sgs-rod/README.md) | A UR5e stands a rod up with one finger and inserts it into a hole |
| [sgs-nut](sgs-nut/README.md) | A UR5e screws a nut onto a stud and spins it down with one finger |
| [sgs-rl](sgs-rl/README.md) | RL training for these three tasks |
| [sgs-yam](sgs-yam/README.md) | The three tasks with a YAM arm and one printable board |
| [sgs-yam/vision](sgs-yam/vision/README.md) | Cameras and render randomization for image policies |
| [g1-tracking](g1-tracking/README.md) | Whole-body motion tracking with a Unitree G1 |
| `cable-tie/` | Close a flexible cable tie with a ratchet; `train.py` starts the training |
| `yam-screw/` | Two YAM arms, an electric screwdriver and M3 screws; the [parts](yam-screw/cad/README.md) are printable. `stage1.py` trains the insertion of the bit |

## Try a scene by hand

[Start-Playground.ps1](Start-Playground.ps1) opens a scene in the editor on Windows.

```powershell
.\examples\playground\Start-Playground.ps1 -Scene examples/soft-goods/panda-sponge/scene.json -Device cpu
```

- `-Device` is `cpu` by default. `-Port` is 8093 by default, and the launcher tries up to 20 ports after it.
- `-EnvironmentRoot` selects another Python environment.
- If no port is available, run `netsh int ipv4 show excludedportrange protocol=tcp` to see the ports that Windows reserves, and choose another one.

See the [editor](../../src/ars/front/editor/web/README.md) for the controls.
