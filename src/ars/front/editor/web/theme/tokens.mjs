// Exact axis and toolbar colors from Blender v4.5.0 U_theme_default (RGBA bytes).
export const theme = {x:'#ff3352',y:'#8bdc00',z:'#2890ff',selected:'#4772b3',background:'#303030'};
// Blender v4.5.0 space_view3d.camera / active; selection does not designate a sensor preview.
export const cameraColors = {normal:'#000000',selected:'#ffa028'};
// Timeline marker colours per control action, taken from the same theme's space_action keytype_* and
// wcol_state values (see theme/README.md for the exact source fields). Unknown actions use keytype_keyframe.
export const actionColors = {
  tcp_target:'#b3dbe8', rigid_drag:'#e8b3cc', release_rigid:'#808080', release_all_rigids:'#808080',
  body_drag:'#e8b3cc', release_body_drag:'#808080',
  move_particles:'#94e575', pin_particles:'#94e575', release_particles:'#808080',
  static_position:'#b3ae36', actuators:'#ffbe33', targets:'#ffbe33', default:'#bfbfbf',
};
// Gripper scale handle and the articulation joint handle (ring / arrow): user_interface gizmo_secondary / gizmo_hi (as
// Blender gizmos); disabled uses wcol_regular.inner.
export const gripperColors = {normal:'#63ffff', hot:'#ffffff', disabled:'#545454'};
// Articulation handles readings next to the joint handle (debug tool), Blender v4.5.0 fields in theme/README.md: anchor space_view3d.transform,
// axis space_view3d.normal, range user_interface.gizmo_a, value gizmo_primary, limit wcol_state.warning,
// error space_view3d.edge_seam, equality space_view3d.edge_crease, disabled wcol_regular.inner.
export const articulationColors = {anchor:'#ffffff', axis:'#22dddd', range:'#4da84d', value:'#f5f14d', limit:'#ac8737',
  error:'#db2512', equality:'#cc0099', disabled:'#545454'};
