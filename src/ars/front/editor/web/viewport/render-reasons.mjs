// Worker reason codes (world/render/registry.py availability, render/stream.py rejections and stops) as user text.
// Shared by the renderer selector (why an option is disabled) and the stream's stop reports.
export const REASON_TEXT = {
  BUSY:'another page is using server rendering', RENDERER_UNKNOWN:'the worker does not know this renderer',
  PARTICLES_UNSUPPORTED:'the scene holds particles / soft bodies, which server rendering does not support', MULTI_WORLD_UNSUPPORTED:'server rendering does not support multi-world scenes',
  JPEG_ENCODER_UNAVAILABLE:'the worker has no JPEG encoder (Pillow)', RENDER_FAILED:'server rendering failed', ENCODE_FAILED:'server encoding failed',
  DISCONNECTED:'server rendering connection lost', ORTHOGRAPHIC:'server rendering has no orthographic projection',
  NYX_UNAVAILABLE:'the worker environment has no Nyx SDK (gs_nyx/torch missing)', OVRTX_UNAVAILABLE:'the worker environment has no OVRTX (ovrtx/usd-core/warp missing)',
  CUDA_REQUIRED:'this renderer needs a CUDA device', GEOMETRY_UNSUPPORTED:'the scene holds geometry this renderer does not support',
  VIEW_UNSUPPORTED:'this renderer does not support the intrinsics of the current camera', APPEARANCE_INVALID:'invalid render appearance (ARS_RENDER_APPEARANCE)',
  OPTION_UNKNOWN:'the renderer does not know this option', OPTION_INVALID:'invalid value of a renderer option',
};
// How to get the renderer back, for reasons the user fixes at launch.
export const REASON_HINT = {
  NYX_UNAVAILABLE:'start with the main environment: Start-Editor.ps1 uses by default <ArtifactRoot>\\envs\\main (with gs-nyx and CUDA torch); if it is not built yet, first run python tools/env/provision_env.py build',
  CUDA_REQUIRED:'start with -Device cuda:0',
};
export const reasonText = code => REASON_TEXT[code] || code || '';

// Selector entry for one capability row: unavailable renderers stay visible, disabled, with the reason in the text
// (Chrome shows no tooltip on a disabled option) and the reason plus fix in `detail`.
export function rendererChoice(row, label) {
  if (row.supported) return {text:label, disabled:false, detail:''};
  const hint = REASON_HINT[row.reason];
  return {text:`${label} · unavailable: ${reasonText(row.reason)}`, disabled:true,
    detail:`${label}Unavailable: ${reasonText(row.reason)}${hint ? '.'+hint : ''}`};
}
