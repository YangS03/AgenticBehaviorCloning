# Art studio

<img src="images/rgb.jpg" width="32%" alt="A quadruped walking through an art studio"> <img src="images/lidar-overlay.jpg" width="32%" alt="LiDAR points drawn over the camera image"> <img src="images/lidar-velodyne-vlp-16.png" width="32%" alt="VLP-16 point cloud">

An ANYmal C with an AgileX PiPER arm on its back walks to a pedestal, picks up a vase, carries it about 2 m to another pedestal and puts it down. Three LiDARs scan the room. The walk comes from a trained policy, and the arm holds the vase by contact only. The room follows Poly Haven [`art_studio`](https://polyhaven.com/a/art_studio) by Oliksiy Yakovlyev (CC0 1.0).

```bash
../venv-ars/bin/python examples/sensing-render/art-studio/run.py --out /tmp/ars-art-studio --device cuda:0 --renderer ovrtx_reference --compare-renderers --fps 25
```

- The run simulates 22 s and writes a video and the LiDAR scans (`velodyne-vlp-16`, `livox-mid-360`, `hokuyo-ust-10lx`).
- `--compare-renderers` renders one view with OVRTX, Nyx and `newton_warp`.
- [`anymal-c-piper-mount.json`](anymal-c-piper-mount.json) describes how the arm is mounted.

## Assets

- **NVIDIA SimReady, CC BY 4.0:** `decor_vase_c01`, `misc_glass_vase_a01`, `cleaning_bucket_painted_a01`, `paint_container_spraycan_a01`, `paint_container_jar_green_a01`.
- **NVIDIA USDCraft, Apache-2.0:** `ds_R199_04`, `ds_R303_10`.
- **Poly Haven, CC0 1.0:** models `horse_statue_01`, `marble_bust_01`, `cassette_player`, `dartboard` and `modern_ceiling_lamp_01`; textures `large_floor_tiles_02`, `grey_plaster_02`, `dirty_concrete`, `rough_plaster_03`, `painted_plaster_wall`, `plywood` and `clay_plaster`; environment `kloofendal_overcast`.
- **Blender:** pedestals, lamps, speakers and the other furniture (`blender_build.py`).
