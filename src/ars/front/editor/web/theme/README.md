# Theme

The colours of the editor come from the default theme of Blender 4.5.0, so that Blender users feel at home. The source is [userdef_default_theme.c](https://raw.githubusercontent.com/blender/blender/v4.5.0/release/datafiles/userdef/userdef_default_theme.c). No Blender code or icon is included.

`tokens.mjs` has the colours of the 3D view, and `style.css` the variables of the page:

| Use | Theme field | Value |
|---|---|---|
| X, Y, Z axis | `xaxis`, `yaxis`, `zaxis` | ff3352, 8bdc00, 2890ff |
| `--region`, `--panel` | `space_properties.back`, `panelcolors.back` | 303030, 3d3d3d |
| `--widget`, `--toolbar`, `--field` | `wcol_regular.inner`, `wcol_toolbar_item.inner`, `wcol_text.inner` | 545454, 282828, 1d1d1d |
| `--text`, `--text-muted` | `wcol_regular.text`, `wcol_menu_back.text` | e6e6e6, 999999 |
| `--selected` | `wcol_regular.inner_sel` | 4772b3 |
| `--error`, `--warning`, `--info`, `--success` | `wcol_state.*` | 771111, ac8737, 28487d, 188625 |
| `--accepted` | (same as `gizmo_primary`) | f5f14d |
| Gripper and joint handles | `gizmo_secondary`, `gizmo_hi` while dragging | 63ffff, ffffff |
| Camera, selected camera | `space_view3d.camera`, `active` | 000000, ffa028 |

`actionColors` gives each kind of action in the timeline a keyframe colour of Blender; which action has which colour is our choice. `articulationColors` is for the joint tool.

Colour never carries information alone; there is always a text next to it. See the [frontend specification](../../../../../../docs/specs/frontend.md#blender-alignment).
