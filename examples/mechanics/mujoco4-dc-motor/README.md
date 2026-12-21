# DC motor and position servo

![A DC motor and a position servo each lifting a lever](images/rgb.jpg)

Two equal levers lift 4 kg from hanging to horizontal. The left one uses a DC motor (`<dcmotor>`) with a 10 A current limit, the right one a `<position>` servo without a limit. The motor stalls at 51°, where gravity equals its largest torque. The servo reaches 87.6°.

```sh
../venv-ars/bin/python examples/mechanics/mujoco4-dc-motor/run.py --out <directory outside the checkout> [--device cuda:0] [--render cuda:0]
```

## Motor parameters

The motor in `rig/model.xml` is a maxon RE 40 (24 V winding) with a 43:1 gear.

| Quantity | Data sheet | MJCF |
|---|---|---|
| Torque constant | 30.2 mN·m/A | `motorconst`, first value 0.0302 |
| Speed constant | 317 rpm/V | `motorconst`, second value 0.030124 V·s/rad |
| Resistance | 0.317 Ω | `resistance` |
| Rotor inertia | 142 g·cm² | `armature="1.42e-5"` |
| Gear | 43:1 | `gear="43"` |
| Current limit | 10 A | `saturation="0 10 0"` |

- With `input="pos"` the control value is the motor shaft angle, 43 times the joint angle.
- The controller gains and the joint damping of 3 N·m·s/rad are chosen for this example, not data sheet values.

See the [robot interfaces](../../../src/ars/world/robots/INTERFACES.md) for the supported options.
