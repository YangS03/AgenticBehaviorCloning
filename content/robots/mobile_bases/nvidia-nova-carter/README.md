# Nova Carter

## Physics checklist

- Source assembly 57.488 kg, corrected to 49.6 kg. The housing alone exceeds the curb rating. Retain the masses of the separately modelled running gear and scale the housing COM tensor by its mass ratio. The source gives no physical cause for the excess. Rated payload is 50 kg. [Manual](https://robotics.segway.com/wp-content/uploads/2023/11/Nova-Carter-Product-Manual-v1.0.pdf)
- The driven tyre contact shapes retain their outer radius and lateral offsets. The rear rocker, passive swivels and caster-wheel axes retain the source poses, friction and travel. [CAD](https://github.com/NVIDIA-ISAAC-ROS/nova_carter/tree/cb00eb3)
- The vendor navigation profile limits travel to 0.7 m/s and yaw to 1 rad/s, with accelerations of 2.5 m/s² and 3.2 rad/s². The manual quotes at least 12 km/h unloaded. [Controller](https://github.com/NVIDIA-ISAAC-ROS/nova_carter/blob/cb00eb3/nova_carter_navigation/params/nova_carter_navigation.yaml)
- Hub velocity servos use half the chassis mass reflected at each drive wheel and a one-timestep response with force limited by the acceleration envelope. Top mount at the area centroid of the upper deck. Hole pattern unverified.
