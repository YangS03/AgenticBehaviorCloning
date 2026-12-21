# Built-in example assets

Scenes read their OBJ files, textures and cut meshes from `<scene>/` in this directory (`ars.base.records.example_assets`); no asset
library is needed. The `SHA256SUMS` of each scene fixes the file contents, and `tests/integration/test_example_assets` checks them.
Git checks the files out byte for byte (`-text` in `.gitattributes`).

Sources and licences:

- **kitchenette, workshop-bench**: library models from NVIDIA SimReady (CC BY 4.0) and NVIDIA USDCraft (Apache 2.0). The `meta.json` in
  each library folder gives the original name and licence. The meshes are derived: axes converted, faces reduced, materials merged
  into atlases.
- **workshop-bench `derived_v6`, `derived_v6_atlases`**: Poly Haven (CC0), repacked meshes and textures.
- **film-peel**: the table and phone are from NVIDIA USDCraft, the mushrooms and yoghurt cup from NVIDIA SimReady; the cup rim and
  the sealing film are derived geometry.
- All other meshes are exported by the modelling script of their example. `rebuild_colliders.py` decomposes the collision parts of the
  Franka table, `rebuild_tray.py` generates the film tray.

Licence texts: `LICENSE-SimReady.txt` and [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0).
