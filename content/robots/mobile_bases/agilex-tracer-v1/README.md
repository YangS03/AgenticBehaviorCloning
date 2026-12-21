# agilex-tracer-v1

## Physics checklist

- 152.39 kg vendor base assembly, 30 kg corrected, 100 kg payload. The 132.39 kg inertial link repeats the Scout Mini chassis. The wheel and swivel inertias repeat the same placeholder. Rescale component masses to 30 kg and reconstruct inertias from their geometry. [Model](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a9/tracer/tracer_description)
- The housing uses a uniform box inertia at the corrected mass. Wheel inertias use solid discs. The per-link mass budget includes the carriers.
- Two velocity-limited wheel hinges and four passive trailing casters. The drive cap is 1.6 m/s and 1.239 N m per wheel. [Specifications](https://docs.trossenrobotics.com/agilex_tracer_docs/specifications.html)
- The deck mount is inferred from the housing. Hole pattern unverified. [Geometry](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/27633a9/tracer/tracer_description)
