// Independently drawn semantic icons; no Blender artwork is redistributed.
export const iconPaths = {
  select:'M5 3l13 10-7 1-3 7z',
  translate:'M12 2v20M2 12h20M8 6l4-4 4 4M8 18l4 4 4-4M6 8l-4 4 4 4M18 8l4 4-4 4',
  rotate:'M19 8a8 8 0 1 0 1 8M19 3v5h-5',
  world:'M12 2a10 10 0 1 0 0 20 10 10 0 1 0 0-20M2 12h20M12 2c-6 6-6 14 0 20 6-6 6-14 0-20',
  local:'M4 18V5M4 18h15M4 18l11-11M1 8l3-3 3 3M16 15l3 3-3 3M11 7h4v4',
  centre:'M12 2v5M12 17v5M2 12h5M17 12h5M12 7a5 5 0 1 0 0 10 5 5 0 1 0 0-10',
  eye:'M2 12c5-9 15-9 20 0-5 9-15 9-20 0M12 8a4 4 0 1 0 0 8 4 4 0 1 0 0-8',
  hidden:'M3 3l18 18M2 12c3-5 6-7 10-7M22 12c-3 5-6 7-10 7',
  play:'M7 3l14 9-14 9z',pause:'M7 3v18M17 3v18',step:'M4 4l12 8-12 8zM20 4v16',
  focus:'M2 8V2h6M16 2h6v6M22 16v6h-6M8 22H2v-6M8 12h8M12 8v8',
  reset:'M4 8a9 9 0 1 1-1 8M4 2v6h6',chevron:'M8 4l8 8-8 8',
  // Workspace redesign: same 24-unit canvas and stroke style.
  chev:'M6 9l6 6 6-6',home:'M3 11l9-8 9 8M5 9v12h14V9',search:'M11 4a7 7 0 1 0 0 14 7 7 0 1 0 0-14M21 21l-5-5',
  keyboard:'M2 6h20v12H2zM6 10h1M10 10h1M14 10h1M18 10h1M7 14h10',plug:'M9 2v6M15 2v6M6 8h12v4a6 6 0 0 1-12 0zM12 18v4',
  layers:'M12 3l10 5-10 5L2 8zM2 13l10 5 10-5',undo:'M9 14L4 9l5-5M4 9h11a5 5 0 0 1 0 10h-3',redo:'M15 14l5-5-5-5M20 9H9a5 5 0 0 0 0 10h3',
  robot:'M9 21h6M12 21v-5M7 16h10l-2-5H9zM10 11l-2-5 6-3 3 3-3 5',cube:'M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10',
  soft:'M4 8c0-2 2-3 4-3h8c2 0 4 1 4 3v8c0 2-2 3-4 3H8c-2 0-4-1-4-3zM8 9h.01M12 12h.01M15 9h.01M9 15h.01M15 15h.01',
  box:'M3 9h18v11H3zM3 9l3-5h12l3 5',tcp:'M12 2v6M12 16v6M2 12h6M16 12h6M12 9a3 3 0 1 0 0 6 3 3 0 1 0 0-6',
  spring:'M12 2v3l-5 2 10 3-10 3 10 3-5 2v4',region:'M4 4h6v6H4zM14 14h6v6h-6zM10 7h4a3 3 0 0 1 3 3v4',
  anchor:'M12 8a2 2 0 1 0 0-4 2 2 0 1 0 0 4M12 8v13M5 13a7 7 0 0 0 14 0M8 11h8',move:'M5 9l-3 3 3 3M9 5l3-3 3 3M15 19l-3 3-3-3M19 9l3 3-3 3M2 12h20M12 2v20',
  info:'M12 2a10 10 0 1 0 0 20 10 10 0 1 0 0-20M12 11v6M12 7.5v.01',check:'M4 12l5 5L20 6',alert:'M12 3l10 18H2zM12 10v5M12 18v.01',close:'M6 6l12 12M18 6L6 18',
  lock:'M6 11h12v10H6zM8 11V7a4 4 0 0 1 8 0v4',gripper:'M7 3v8l3 3v7M17 3v8l-3 3v7M7 7h10',pin:'M12 17v5M5 17h14l-2-4V5h1V2H6v3h1v8z',
  flag:'M5 21V4M5 4h11l-2 4 2 4H5',fit:'M3 9V4h5M21 9V4h-5M3 15v5h5M21 15v5h-5M7 12h10',minus:'M5 12h14',plus:'M12 5v14M5 12h14',
  latest:'M5 5l7 7-7 7M13 5l7 7-7 7',export:'M12 3v12M7 8l5-5 5 5M4 15v5h16v-5',
  // Agent CLI panel: terminal window with prompt chevron, same canvas and stroke.
  terminal:'M3 4h18v16H3zM7 9l3 3-3 3M12 15h5',
  // Attach the current view to an agent message: camera body with lens.
  camera:'M3 8h4l2-3h6l2 3h4v11H3zM12 16.5a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7',
  // Panel collapse: small filled triangle on the splitter, pointing where the panel goes.
  fold:'M15 5L8 12l7 7z',
  // Joint handle tool J: an octahedral bone between two ball joints.
  joint:'M6.8 17.2L7.2 12L18.2 5.8L12 16.8ZM7.2 12L12 16.8M5 16.5a2.5 2.5 0 1 0 0 5a2.5 2.5 0 1 0 0-5M19.5 2.7a1.8 1.8 0 1 0 0 3.6a1.8 1.8 0 1 0 0-3.6',

};
export function icon(name) {return `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${iconPaths[name] || iconPaths.centre}"/></svg>`;}
