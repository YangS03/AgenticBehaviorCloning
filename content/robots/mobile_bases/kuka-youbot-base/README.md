# KUKA youBot base

## Physics checklist

- The URDF sums to 28 kg (22 kg housing and four 1.5 kg modules); scale the mass fractions to the 20 kg platform rating. The housing tensor exceeds the dimensions of the mobile platform, so use its xacro box dimensions and wheel cylinders. [Platform and six M8 deck holes](https://www.aetlabs.com/wp-content/uploads/2016/05/youBot_data_sheet.pdf)
- [Hardware calibration](https://github.com/youbot/youbot_driver/blob/814989dc4337dc6c41236301819780ddf120b5e7/config/youbot-base.cfg) gives a 0.47 m wheelbase, 0.30 m track and 47.5 mm wheel radius. The 10 rad/s Gazebo limit gives 0.475 m/s versus the platform rating of 0.8 m/s. Each wheel has a 30 Nm model effort limit and a single passive equivalent roller. The [source xacro](https://github.com/a2s-institute/youbot_description/tree/cffac5de2c4c821aa7e62c62df31cb2f8c08d535) represents the wheels with primitives.
