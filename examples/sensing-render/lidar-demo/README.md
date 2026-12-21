# LiDAR

<img src="images/rgb.jpg" width="32%" alt="A room with a red ball and boxes"> <img src="images/lidar-overlay.jpg" width="32%" alt="LiDAR points drawn over the camera image"> <img src="images/lidar-livox-mid-360.png" width="32%" alt="Mid-360 point cloud">

Three LiDAR models scan a room of 10 × 7 m: VLP-16, Mid-360 and UST-10LX. Each gives ideal ranges and the output of a measurement model. Needs CUDA.

```sh
../venv-ars/bin/python examples/sensing-render/lidar-demo/run.py --out <directory outside the checkout>
```

The script writes the picture `lidar_demo.png` and `report.json`. It shows:

- **Noise:** the VLP-16 has a median range error of 16 mm. A beam that hits an edge returns a point between the two surfaces.
- **Motion:** at 5 m/s the scan is distorted, because each point is taken from a different place. Correcting this is up to you.
- **Coverage:** the Mid-360 does not repeat its pattern, so ten scans cover much more than one. The UST-10LX does not see the 90° behind it.
- **Dark surfaces:** the maximum range depends on reflectivity. Far, dark objects return no point.

`range_ideal` belongs to the privileged channel and is not visible to an agent under test.

## Cost

`bench.py --out <dir>` measures the cost for many worlds. It grows with the number of rays, and rendering 4,096 worlds at full VLP-16 resolution costs several times as much as the physics. For reinforcement learning, use fewer columns and one ray per beam:

```python
scan, measurement = lidar_model(spec, stream)
NewtonLidar(newton_model, dict(scan, columns=450), dict(measurement, beam_samples=1))
```
