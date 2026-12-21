# Franka TMR v0.2

## Physics checklist

- Model 118.538 kg scaled to 130 kg, payload 125 kg. The [prototype manual](https://franka.de/hubfs/Prototype%20Manual%20and%20Datasheets%20_Mobile%20FR3%20Duo_R04245_EN.pdf) specifies this revision; the [two-pager](https://franka.de/hubfs/TMR_TwoPager_digital.pdf) lists 100 kg.
- Two powered Argo units, two trailing casters and a passive rear rocker. Hub limit 20 rad/s yields 1 m/s with 50 mm wheels. Manual maximum is 1.5 m/s. [Model](https://github.com/frankarobotics/franka_description/tree/7aeeddc449edf8d62b594f9e36a81da53e7796f9/robots/tmrv0_2)
- Top port uses the native spine attachment.
- The pack uses the force-limited `dynamic_planar` drive, because a driven wheel can lose its load with wheel control. It keeps the complete caster and rocker assembly.
