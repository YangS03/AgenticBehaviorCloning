// Articulation handles (debug tool) on the articulation-debug scene (examples/dev/articulation-debug).
// usage: node articulation-browser.mjs <candidate url> <output dir> [main url]
// With a main url (a main that already has the joint tool J and panel folds), the tool-off page is compared with main first: same pixels (nothing selected, and per selection
// outside the inspector card that main shows) and the same requests. Then, on the candidate: turn the tool on, find
// the one joint handle of a selected link in the viewport pixels (gizmo_secondary), drag it with the pointer -- the
// correct drawer's arrow, the right door's ring and their misconfigured copies -- read the physical result from the
// published state and the diagnosis from the inspector card, check that robots get nothing, and turn the tool off.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import {loadChromium,readTarget} from './browser/harness.mjs';
const chromium=await loadChromium();
const [targetArg,outArg,mainUrl]=process.argv.slice(2),{url}=readTarget(targetArg),out=path.resolve(outArg);fs.mkdirSync(out,{recursive:true});
// DOM rasterised on the CPU: with GPU raster two pages of the same server differ in a few dozen icon / corner
// anti-aliasing pixels, which would hide or fake a pixel difference. WebGL still uses the GPU.
const browser=await chromium.launch({channel:'msedge',headless:true,args:['--disable-gpu-rasterization','--force-color-profile=srgb']});
const result={checks:[],errors:[],measurements:{}};
const act=r=>r.command?.name==='interaction_update'?r.command.payload.action:r.command;
async function open(target){
  const page=await browser.newPage({viewport:{width:1366,height:768}}),log={commands:[],http:[],states:[]};
  page.setDefaultTimeout(60000);page.on('pageerror',e=>result.errors.push(e.message));
  page.on('request',r=>log.http.push(r.method()+' '+new URL(r.url()).pathname));
  page.on('websocket',ws=>{ws.on('framesent',e=>{try{const r=JSON.parse(e.payload);if(r.command)log.commands.push(r);}catch{}});
    ws.on('framereceived',e=>{try{const r=JSON.parse(e.payload);if(r.type==='state'){log.states.push(r.state);if(log.states.length>200)log.states.shift();}}catch{}});});
  await page.goto(target);await page.getByText('Connected · actual state',{exact:true}).waitFor();await page.waitForTimeout(1500);
  return {page,log};
}
// Pixel difference of two PNG screenshots, counted in the page (no image library needed).
async function diff(page,a,b,clip=null){
  return page.evaluate(async([a,b,clip])=>{
    const load=src=>new Promise(r=>{const i=new Image();i.onload=()=>r(i);i.src='data:image/png;base64,'+src;});
    const [x,y]=await Promise.all([load(a),load(b)]);if(x.width!==y.width||x.height!==y.height)return {different:-1};
    const pixels=img=>{const c=document.createElement('canvas');c.width=img.width;c.height=img.height;const g=c.getContext('2d');g.drawImage(img,0,0);return g.getImageData(0,0,c.width,c.height).data;};
    // `visible` counts pixels whose largest channel difference exceeds 3 levels; `where` lists the differing pixels
    // outside the clip (capped) so they can be compared with the main-against-main reference.
    const p=pixels(x),q=pixels(y);let different=0,outside=0,visible=0,visibleOutside=0,maxDelta=0;const where=[];
    for(let i=0;i<p.length;i+=4){
      const d=Math.max(Math.abs(p[i]-q[i]),Math.abs(p[i+1]-q[i+1]),Math.abs(p[i+2]-q[i+2]),Math.abs(p[i+3]-q[i+3]));if(!d)continue;
      const px=(i/4)%x.width,py=Math.floor(i/4/x.width),out=!clip||px<clip.x||px>=clip.x+clip.width||py<clip.y||py>=clip.y+clip.height;
      different++;if(out){outside++;if(where.length<20000)where.push(i/4);}if(d>3){visible++;if(out)visibleOutside++;}if(out)maxDelta=Math.max(maxDelta,d);
    }
    return {different,outside,visible,visibleOutside,maxDeltaOutside:maxDelta,total:p.length/4,where};
  },[a.toString('base64'),b.toString('base64'),clip]);
}
// Handle pixels in the viewport (navigation widget excluded), pointer parked outside the viewport so nothing is
// hovered: `cyan` = gizmo_secondary 63ffff (also when anti-aliased against the scene), x / y / z = the free G/R gizmo
// theme axis colours, `box` = the selection box ffba62. `points` lists cyan pixels (capped).
async function handlePixels(page){
  await page.mouse.move(2,2);await page.waitForTimeout(400);
  const shot=await page.screenshot(),vp=await page.locator('#viewport').boundingBox(),nav=await page.locator('#navigation').boundingBox().catch(()=>null);
  return page.evaluate(async([src,vp,nav])=>{
    const img=await new Promise(r=>{const i=new Image();i.onload=()=>r(i);i.src='data:image/png;base64,'+src;});
    const c=document.createElement('canvas');c.width=img.width;c.height=img.height;const g=c.getContext('2d');g.drawImage(img,0,0);const d=g.getImageData(0,0,c.width,c.height).data;
    const n={cyan:0,x:0,y:0,z:0,box:0},points=[];
    for(let py=Math.ceil(vp.y);py<Math.floor(vp.y+vp.height);py++)for(let px=Math.ceil(vp.x);px<Math.floor(vp.x+vp.width);px++){
      if(nav&&px>=nav.x&&px<nav.x+nav.width&&py>=nav.y&&py<nav.y+nav.height)continue;
      const i=(py*c.width+px)*4,r=d[i],gg=d[i+1],b=d[i+2];
      if(gg>200&&b>200&&Math.abs(gg-b)<24&&r>=72&&r<=135){n.cyan++;if(points.length<6000)points.push([px,py]);}
      else if(r>225&&gg<90&&b>50&&b<120)n.x++;
      else if(r>110&&r<170&&gg>190&&b<50)n.y++;
      else if(r<70&&gg>120&&gg<170&&b>225)n.z++;
      else if(r>235&&gg>165&&gg<210&&b>70&&b<120)n.box++;
    }
    return {...n,points};
  },[shot.toString('base64'),vp,nav]);
}
const summary=({points,...n})=>n;
const names=log=>[...new Set(log.commands.map(r=>act(r)?.name))].sort();
const latest=log=>log.states.at(-1);
function bodyIndex(state,entity,link){const i=state.body_names.findIndex(n=>n.startsWith(entity+'/')&&n.split('/').pop()===link);assert(i>=0,entity+'/'+link);return i;}
const yaw=q=>2*Math.atan2(q[2],q[3]);
const wrap=a=>Math.atan2(Math.sin(a),Math.cos(a));
async function selectEntity(page,entity){await page.locator('.tree-entity button.entity',{hasText:entity}).first().click();await page.waitForTimeout(400);}
const payloads=(log,body)=>log.commands.filter(r=>act(r)?.name==='body_drag'&&act(r).payload.body===body).map(r=>act(r).payload);
// Pointer drag of the joint handle: grip it near its outermost pixel, probe four screen directions, then keep moving
// in the one that increases `measure(payload)` (the body_drag target sent while running) until it reaches `goal`.
async function dragHandle(page,log,body,measure,goal,max=480){
  const px=await handlePixels(page);assert(px.cyan>=20,`no joint handle pixels (${px.cyan})`);
  const cx=px.points.reduce((s,p)=>s+p[0],0)/px.points.length,cy=px.points.reduce((s,p)=>s+p[1],0)/px.points.length;
  const far=px.points.reduce((a,p)=>Math.hypot(p[0]-cx,p[1]-cy)>Math.hypot(a[0]-cx,a[1]-cy)?p:a);
  const grip=[cx+.92*(far[0]-cx),cy+.92*(far[1]-cy)],before=payloads(log,body).length;
  const value=()=>{const p=payloads(log,body);return p.length>before?measure(p.at(-1)):0;};
  await page.mouse.move(grip[0],grip[1],{steps:4});await page.waitForTimeout(200);await page.mouse.down();await page.waitForTimeout(150);
  let best=null;
  for(const d of [[1,0],[0,1],[-1,0],[0,-1]]){
    await page.mouse.move(grip[0]+d[0]*30,grip[1]+d[1]*30,{steps:6});await page.waitForTimeout(250);const v=value();if(!best||v>best.v)best={d,v};
    await page.mouse.move(grip[0],grip[1],{steps:6});await page.waitForTimeout(150);
  }
  let k=30;
  if(best.v>0)while(value()<goal&&k<max){k+=8;await page.mouse.move(grip[0]+best.d[0]*k,grip[1]+best.d[1]*k);await page.waitForTimeout(60);}
  await page.mouse.up();await page.waitForTimeout(200);
  return {pixels:summary(px),centre:[cx,cy],grip,direction:best.d,probe:best.v,distance:k,value:value(),sent:payloads(log,body).length-before,payload:payloads(log,body).at(-1)};
}
try{
  if(mainUrl){
    // Reference: headless Edge draws a few dozen icon / rounded-corner pixels (history bar, filter pills) differently
    // in two pages of the *same* main server (0-80 pixels, varying per page). A second main page measures that; a
    // candidate pixel counts as different only if it matches neither main page.
    const main=await open(mainUrl),cand=await open(url),ref=await open(mainUrl);
    // Transient toasts (“Scene ready”) depend on when each page connected: wait until both have none.
    const calm=p=>p.waitForFunction(()=>!document.querySelector('#toasts .toast'),null,{timeout:30000});
    await Promise.all([calm(main.page),calm(cand.page),calm(ref.page)]);
    // A screenshot once two consecutive ones agree: CSS transitions after load (main against itself differs by a
    // few dozen anti-aliased corner pixels on the first shot) must not count as a difference.
    // Each page is brought to the front first: the page opened last otherwise renders as the focused one.
    const settled=async p=>{await p.bringToFront();await p.waitForTimeout(250);let a=await p.screenshot();for(let k=0;k<20;k++){await p.waitForTimeout(250);const b=await p.screenshot();if(a.equals(b))return b;a=b;}return a;};
    const cardClip=async p=>{const l=p.locator('#articulationCard');if(!await l.isVisible().catch(()=>false))return null;const card=await l.boundingBox();return {x:Math.floor(card.x)-12,y:Math.floor(card.y),width:Math.ceil(card.width)+24,height:768-Math.floor(card.y)};};
    for(const [name,select] of [['nothing',null],['arm','arm'],['cabinet','cabinet']]){
      if(select){for(const p of [main.page,cand.page,ref.page])await selectEntity(p,select);await Promise.all([calm(main.page),calm(cand.page),calm(ref.page)]);}
      const a=await settled(main.page),b=await settled(cand.page),c=await settled(ref.page);fs.writeFileSync(path.join(out,`off-main-${name}.png`),a);fs.writeFileSync(path.join(out,`off-cand-${name}.png`),b);
      // No card while the joint tool is not chosen; a main that still shows one for an articulated object is clipped there.
      const candCard=await cardClip(cand.page),mainCard=await cardClip(main.page),clip=candCard||mainCard;
      const {where,...d}=await diff(cand.page,a,b,clip),{where:other}=await diff(cand.page,c,b,clip),{where:_,...n}=await diff(cand.page,a,c);
      const second=new Set(other);
      result.measurements['off-'+name]={...d,candCard:Boolean(candCard),mainCard:Boolean(mainCard),mainVsMain:n.different,beyondMainVsMain:where.filter(i=>second.has(i)).length};
    }
    // Palette: the only other visible difference is the toggle row.
    for(const p of [main.page,cand.page]){await p.keyboard.press('Control+k');await p.waitForTimeout(200);}
    result.measurements.palette={main:await main.page.locator('#paletteList li').count(),cand:await cand.page.locator('#paletteList li').count()};
    for(const p of [main.page,cand.page]){await p.keyboard.press('Escape');}
    await cand.page.waitForTimeout(3000);await main.page.waitForTimeout(3000);
    // Manifest ids are per server; GET /startup is only polled by a page that connects while the server is still starting.
    const paths=log=>[...new Set(log.http.map(p=>p.replace(/\/manifest\/[0-9a-f]+\//,'/manifest/*/')).filter(p=>p!=='GET /startup'))].sort();
    result.measurements.requests={main:names(main.log),cand:names(cand.log),mainHttp:paths(main.log),candHttp:paths(cand.log)};
    assert.equal(result.measurements['off-nothing'].beyondMainVsMain,0,'tool off, nothing selected: pixel-identical (beyond main-vs-main raster noise)');
    assert(!result.measurements['off-nothing'].candCard&&!result.measurements['off-nothing'].mainCard);
    for(const k of ['off-arm','off-cabinet'])assert.equal(result.measurements[k].beyondMainVsMain,0,k+': differences only inside the card column');
    for(const k of ['off-arm','off-cabinet'])assert(!result.measurements[k].candCard,k+': no card while the joint tool is not chosen');
    assert.deepEqual(result.measurements.requests.cand,result.measurements.requests.main,'tool off: same command names');
    assert.deepEqual(result.measurements.requests.candHttp,result.measurements.requests.mainHttp,'tool off: same HTTP paths');
    assert(!cand.log.commands.some(r=>['articulation_info','body_drag','release_body_drag'].includes(act(r)?.name)));
    result.checks.push('tool off: pixel-identical with nothing selected, no card for the arm or the cabinet, no new requests');
    await main.page.close();await cand.page.close();await ref.page.close();
  }
  const {page,log}=await open(url);
  await page.locator('#acquire').click();await page.getByText('You have control',{exact:true}).waitFor();
  const baseline=await handlePixels(page),domBefore=await page.evaluate(()=>document.querySelectorAll('#viewport *').length);
  result.measurements.baselinePixels=summary(baseline);
  await page.locator('[data-tool=joint]').click();
  await page.locator('.tree-target[title="cabinet / drawer · joint handle"]').waitFor();
  assert(log.commands.some(r=>r.command.name==='articulation_info'));result.checks.push('toolbar joint tool J turns the handles on; link targets listed');
  const pick=async label=>{await page.locator(`.tree-target[title="${label} · joint handle"]`).click();await page.waitForTimeout(400);};
  const play=async()=>{await page.locator('#play').click();await page.locator('#play.running:not(.pending)').waitFor();await page.waitForTimeout(200);};
  const pause=async()=>{await page.locator('#play.running:not(.pending)').click();await page.waitForFunction(()=>document.querySelector('#playback').textContent==='Paused');await page.waitForTimeout(400);};
  const hint=()=>page.locator('[data-articulation=hint]').innerText();
  const cardText=()=>page.locator('#articulationCard').innerText();
  const tool=async()=>page.evaluate(()=>document.querySelector('[data-tool][aria-pressed=true]')?.dataset.tool);
  // No text in the viewport: no label DOM, nothing added under #viewport, only the one cyan handle (no free G/R axes,
  // no selection box beyond what the nothing-selected view already has).
  const noText=async key=>{
    const v={labels:await page.locator('[data-articulation=label]').count(),dom:await page.evaluate(()=>document.querySelectorAll('#viewport *').length)-domBefore};
    assert.equal(v.labels,0,key+': label DOM');assert.equal(v.dom,0,key+': DOM added to the viewport');return v;
  };
  const onlyHandle=(px,key)=>{for(const k of ['x','y','z','box'])assert(px[k]<=baseline[k]+30,`${key}: ${k} pixels ${px[k]} (baseline ${baseline[k]})`);assert(px.cyan>=20,key+': handle visible');};
  // Prismatic: one arrow along the slide axis; pulled to 0.45 m, the drawer stops at its 0.3 m limit.
  let s0=latest(log),i=bodyIndex(s0,'cabinet','drawer'),body=s0.body_names[i],p0=s0.body_q[i];
  await pick('cabinet / drawer');
  const drawerPx=await handlePixels(page);onlyHandle(drawerPx,'drawer');await page.screenshot({path:path.join(out,'drawer-handle.png')});
  result.measurements.drawerSelected={tool:await tool(),pixels:summary(drawerPx),...await noText('drawer')};
  assert.equal(result.measurements.drawerSelected.tool,'joint');
  await play();
  const dd=await dragHandle(page,log,body,p=>p.position[0]-p0[0],.45);
  await page.waitForTimeout(3500);await pause();let p1=latest(log).body_q[i];
  result.measurements.drawer={drag:{...dd,payload:undefined},targetDelta:dd.payload&&dd.payload.position.map((v,k)=>v-p0[k]),dx:p1[0]-p0[0],dy:p1[1]-p0[1],dz:p1[2]-p0[2],hint:await hint()};
  await page.screenshot({path:path.join(out,'prismatic.png')});
  const td=result.measurements.drawer.targetDelta;
  assert(td&&td[0]>=.4&&Math.abs(td[1])<1e-6&&Math.abs(td[2])<1e-6,'the arrow moves the target only along x: '+JSON.stringify(td));
  assert(Math.abs(result.measurements.drawer.dx-.3)<.015&&Math.abs(result.measurements.drawer.dy)<.004&&Math.abs(result.measurements.drawer.dz)<.004,JSON.stringify(result.measurements.drawer));
  assert.match(result.measurements.drawer.hint,/limit/);assert.match(await cardText(),/drawer_slide/);
  result.checks.push('drawer: one arrow (no free axes, box or text); pointer drag along it slides the drawer to its 0.3 m limit; card shows Limit');
  // Revolute: one ring about the hinge axis through the anchor; turned to 2 rad, the door stops at its 1.6 rad limit
  // and its anchor (the body origin, on the hinge) does not move.
  const turn=async(label,entity,goal)=>{
    const k=bodyIndex(s0,entity,'right_door'),b=s0.body_names[k],q0=latest(log).body_q[k];await pick(label);
    const px=await handlePixels(page),selected={tool:await tool(),pixels:summary(px),...await noText(label)};onlyHandle(px,label);
    await page.screenshot({path:path.join(out,(entity==='cabinet'?'door-ring':'misconfigured-door-ring')+'.png')});
    await play();const drag=await dragHandle(page,log,b,p=>wrap(yaw(p.quaternion)-yaw(q0.slice(3))),goal);
    await page.waitForTimeout(3500);await pause();
    const q1=latest(log).body_q[k];
    return {selected,drag:{...drag,payload:undefined},targetYaw:drag.value,targetMoved:drag.payload&&Math.hypot(...drag.payload.position.map((v,j)=>v-q0[j])),
      yaw:wrap(yaw(q1.slice(3))-yaw(q0.slice(3))),moved:Math.hypot(q1[0]-q0[0],q1[1]-q0[1],q1[2]-q0[2]),hint:await hint(),k,q0};
  };
  const door=await turn('cabinet / right_door','cabinet',2);await page.screenshot({path:path.join(out,'revolute.png')});
  result.measurements.door={...door,k:undefined,q0:undefined};
  assert.equal(door.selected.tool,'joint','a hinge link keeps the joint tool');
  assert(door.targetYaw>=1.9&&door.targetMoved<1e-6,'the ring turns the target about the hinge: '+JSON.stringify(result.measurements.door.drag));
  assert(door.yaw>1.4&&door.yaw<1.6+.03&&door.moved<.004,JSON.stringify(result.measurements.door));
  assert.match(door.hint,/limit/);
  result.checks.push('right door: one ring; pointer drag turns it to its 1.6 rad limit about the hinge, anchor fixed; card shows Limit');
  // R modal is the same handle: mouse left closes the door about its hinge.
  {
    await play();const box=await page.locator('#viewport').boundingBox(),cx=box.x+box.width/2,cy=box.y+box.height/2;
    await page.mouse.move(cx,cy);await page.locator('#viewport').focus();await page.keyboard.press('r');await page.mouse.move(cx-120,cy,{steps:10});await page.keyboard.press('Enter');
    await page.waitForTimeout(3500);await pause();const q1=latest(log).body_q[door.k];
    result.measurements.doorModal={yaw:wrap(yaw(q1.slice(3))-yaw(door.q0.slice(3))),moved:Math.hypot(q1[0]-door.q0[0],q1[1]-door.q0[1],q1[2]-door.q0[2])};
    assert(result.measurements.doorModal.yaw<door.yaw-.5&&result.measurements.doorModal.moved<.004,JSON.stringify(result.measurements.doorModal));
    result.checks.push('R modal turns the door back about its hinge only');
  }
  // Misconfigured drawer (slide axis z): its arrow is vertical, which shows the error; pulled out numerically along x
  // it does not follow and the card names the constraint.
  i=bodyIndex(s0,'cabinet_misconfigured','drawer');body=s0.body_names[i];p0=latest(log).body_q[i];
  await pick('cabinet_misconfigured / drawer');onlyHandle(await handlePixels(page),'misconfigured drawer');
  await play();const md=await dragHandle(page,log,body,p=>p.position[2]-p0[2],.05,200);await page.waitForTimeout(2000);await pause();
  const mdTarget=md.payload&&md.payload.position.map((v,k)=>v-p0[k]),mdHint=await hint();
  await page.screenshot({path:path.join(out,'misconfigured-drawer-arrow.png')});
  assert(mdTarget&&Math.abs(mdTarget[0])<1e-6&&Math.abs(mdTarget[1])<1e-6&&Math.abs(mdTarget[2])>.01,'misconfigured arrow is along z: '+JSON.stringify(mdTarget));
  await page.locator('#targetX:enabled').waitFor();
  const x=Number(await page.locator('#targetX').inputValue());await page.locator('#targetX').fill(String(x+.3));await page.locator('#applyTarget').click();await page.waitForTimeout(300);
  await play();await page.waitForTimeout(2500);await pause();p1=latest(log).body_q[i];
  result.measurements.misconfiguredDrawer={arrowTargetDelta:mdTarget,arrowHint:mdHint,dx:p1[0]-p0[0],dz:p1[2]-p0[2],hint:await hint()};
  await page.screenshot({path:path.join(out,'misconfigured-drawer.png')});
  assert(Math.abs(result.measurements.misconfiguredDrawer.dx)<.01,JSON.stringify(result.measurements.misconfiguredDrawer));assert.match(result.measurements.misconfiguredDrawer.hint,/constraint/);
  result.checks.push('misconfigured drawer: arrow drawn along z; a numeric pull along x does not move it and the card names the constraint');
  // Misconfigured right door (range -1.6..0): turning it outwards with its ring is stopped by the limit at once.
  const bad=await turn('cabinet_misconfigured / right_door','cabinet_misconfigured',1);await page.screenshot({path:path.join(out,'misconfigured-door.png')});
  result.measurements.misconfiguredDoor={...bad,k:undefined,q0:undefined};
  assert(bad.targetYaw>=.9&&bad.yaw<.03,JSON.stringify(result.measurements.misconfiguredDoor));assert.match(bad.hint,/limit/);
  result.checks.push('misconfigured door (wrong range sign): ring drag outwards does not open it; card shows Limit');
  // Robots are TCP-driven: selecting the arm or its TCP with the tool on shows no handle, card, link row or request.
  {
    const infos=()=>log.commands.filter(r=>['articulation_info','body_drag'].includes(act(r)?.name)).length,n0=infos();
    await selectEntity(page,'arm');
    const armCard=await page.locator('#articulationCard').isVisible(),armPx=await handlePixels(page);
    await page.locator('.tree-target').filter({hasText:'/ TCP'}).first().click();await page.waitForTimeout(400);
    const tcpCard=await page.locator('#articulationCard').isVisible(),tcpPx=await handlePixels(page);
    await page.screenshot({path:path.join(out,'robot-selected.png')});
    await page.keyboard.press('Control+k');await page.locator('#commandInput').fill('Joint handle');await page.waitForTimeout(300);
    // The tool row (Tool: joint handle (debug)) is scene-level; no arm link is ever listed.
    const rows=await page.locator('#paletteList li',{hasText:'Tool: joint handle (debug)'}).count(),armRows=await page.locator('#paletteList li',{hasText:'arm /'}).filter({hasText:'Joint handle'}).count();await page.keyboard.press('Escape');
    const armDrags=log.commands.filter(r=>act(r)?.name==='body_drag'&&act(r).payload.body.startsWith('arm/')).length;
    result.measurements.robot={armCard,tcpCard,armCyan:armPx.cyan,tcpCyan:tcpPx.cyan,baselineCyan:baseline.cyan,paletteRows:rows,armPaletteRows:armRows,requests:infos()-n0,armDrags,armTargets:await page.locator('.tree-target[title^="arm /"][title$="· joint handle"]').count()};
    const r=result.measurements.robot;
    assert(!r.armCard&&!r.tcpCard&&r.paletteRows===1&&r.armPaletteRows===0&&r.requests===0&&r.armDrags===0&&r.armTargets===0,JSON.stringify(r));
    assert(r.armCyan<=baseline.cyan+30&&r.tcpCyan<=baseline.cyan+30,JSON.stringify(r));
    result.checks.push('robot (arm / TCP) selected with the tool on: no handle, card, arm link rows, link targets or articulation requests');
  }
  // Leaving the joint tool (select tool): release sent, link targets and handle gone.
  await selectEntity(page,'cabinet');await page.locator('[data-tool=select]').click();await page.waitForTimeout(800);
  assert(log.commands.some(r=>r.command.name==='release_body_drag'));assert.equal(await page.locator('.tree-target[title$="· joint handle"]').count(),0);
  assert(!('body_drag' in latest(log))||!latest(log).body_drag?.active);
  const offPx=await handlePixels(page);result.measurements.offAgain=summary(offPx);assert(offPx.cyan<=baseline.cyan+30);
  await page.screenshot({path:path.join(out,'off-again.png')});result.checks.push('leaving the joint tool releases the drag and removes targets and handle');
  result.status=result.errors.length?'FAIL':'PASS';
}catch(e){result.status='FAIL';result.failure=e.stack;for(const p of browser.contexts().flatMap(c=>c.pages()))await p.screenshot({path:path.join(out,'failure-'+Math.random().toString(36).slice(2,6)+'.png')}).catch(()=>{});}
finally{fs.writeFileSync(path.join(out,'browser.json'),JSON.stringify(result,null,2));console.log(JSON.stringify({status:result.status,checks:result.checks,measurements:result.measurements,errors:result.errors,failure:result.failure}));await browser.close();}
