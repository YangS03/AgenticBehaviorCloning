# KG-RND-001 `newton_warp` draws textured OBJ meshes too dark

The renderer multiplies the texture by a shape colour that already is the average colour of the texture. The thigh of the ANYmal D appears about seven times too dark. RGB images are affected, also in reinforcement learning; depth and LiDAR are not.

**Workaround.** Render with Nyx or OVRTX (`camera_renderer`) if colour matters.
