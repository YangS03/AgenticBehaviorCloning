# Neobotix MPO-500

## Physics checklist

- The model contains a round 64 kg body and four 1 kg wheels. The standard published configuration weighs 105 kg. Preserve the 1 kg wheel masses and assign the remaining 101 kg to the housing; module and battery contributions are not itemized. The single repeated housing inertia is replaced using the CAD housing envelope about its centre. Tyre tensors use the published radius and CAD width. [Model](https://github.com/neobotix/neo_mpo_500-2/tree/8f0c77caf34bf815f17a8acac9db5732997433a2) · [Specifications](https://www.neobotix-robots.com/media/images/downloads/Datenbl%C3%A4tter/Data-Sheet_MPO-500.pdf)
- Standard payload 80.0 kg. The 250 kg high-payload option uses a different configuration. [Datasheet](https://www.neobotix-robots.com/media/images/downloads/Datenbl%C3%A4tter/Data-Sheet_MPO-500.pdf)
- mecanum drive, wheel radius 0.127 m. The navigation configuration sets 0.6 m/s, 0.25 m/s² and 0.8 rad/s. [Controller](https://github.com/neobotix/neo_mpo_500-2/tree/8f0c77caf34bf815f17a8acac9db5732997433a2/configs/navigation/navigation.yaml)
- Ports use upper CAD deck faces. Bolt pattern unverified.
