# mir-100

## Physics checklist

- 67.039 kg source chassis and wheel assembly, corrected to 62.5 kg with a 100 kg payload rating. The model uses the 2018 67 kg assembly. The supplied manufacturer sheet gives 62.5 kg and the 900 mm footprint matching the mesh. Later 70 kg versions differ. [Manufacturer sheet](https://howtorobot.com/sites/default/files/2021-12/mir100-datasheet_%282%291.pdf)
- Keep the rearward battery mass centre, 500 × 300 × 200 mm inertial envelope, wheel mass and fork tensors. Subtract running gear from curb mass before computing housing inertia. [Source xacro](https://github.com/DFKI-NI/mir_robot/tree/0f32785/mir_description/urdf/include/mir_v1.urdf.xacro)
- Forward speed 1.5 m/s rated, model limit 1.25 m/s. Two drive hubs and four swivelling casters. Effort is capped at 2.930 Nm per hub, based on 1.5 m/s² acceleration.
- Load plate at 0.358 m with inferred fixture interface.
