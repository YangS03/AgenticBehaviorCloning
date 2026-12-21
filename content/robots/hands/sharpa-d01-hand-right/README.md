# Sharpa D01 hand, right

The end effector of the [Sharpa North D01-W](../../mobile_manipulators/sharpa-d01-w/README.md) as a separate part. Put it back on the [robot with bare wrists](../../mobile_manipulators/sharpa-d01-w-nohand/README.md) or compose it with another arm by `ars robots compose-tree`.

## Interface

- `hand`: 22 joint position targets (rad).
- Port `mount`, standard `sharpa:d01-w-wrist`.

Mass: 1.241 kg.

## Limits

Verified physics timestep: 2.5 ms ([timestep_checks.json](timestep_checks.json)). All checks pass.

## Use

`ars robots prepare content/robots/hands/sharpa-d01-hand-right/manifest.json --source-root content/robots/hands/sharpa-d01-hand-right --cache-root <cache>`

`<cache>` is a directory outside the repository. How scenes and compositions use a pack: [robot library](../../README.md).

## Source and licence

[sharpa-robotics/sharpa-urdf-usd-xml](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/8007f8aba499373bf6cae0e5c2d8fd10148cae36/d01/ha2.0/d01-w-w01), Apache-2.0, copyright Sharpa Group.
