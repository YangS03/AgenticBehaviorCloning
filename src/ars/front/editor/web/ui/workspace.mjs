import { icon } from '../assets/icons/icons.mjs';
export const $ = id => document.getElementById(id);
const LAYOUT_KEY='ars.workspace.v2', DEFAULTS={left:260,right:340,agent:380};
const LIMITS={left:[200,420],right:[280,520],agent:[280,720]};
const SIDES=Object.keys(DEFAULTS);
export const clampWidth=(side,value)=>Math.max(LIMITS[side][0],Math.min(LIMITS[side][1],value||DEFAULTS[side]));
// The left column grows rightwards from its left edge; every other column grows leftwards from its own right edge,
// so a column that is not at the window edge (the inspector while the agent column is open) still follows the pointer.
export const dragWidth=(side,rect,clientX)=>side==='left'?clientX-rect.left:rect.right-clientX;
export function readLayout(){try{return JSON.parse(localStorage.getItem(LAYOUT_KEY)||'{}');}catch{return {};}}
export function writeLayout(value){try{localStorage.setItem(LAYOUT_KEY,JSON.stringify(value));}catch{}}
// Collapsed columns live in the same personal layout record as the widths ({left,right,agent,collapsed:[side]}).
// Folding never touches a saved width, so a restored column comes back at the width it had.
export const isFolded=(saved,side)=>Array.isArray(saved.collapsed)&&saved.collapsed.includes(side);
export function setFolded(saved,side,on){const folded=SIDES.filter(s=>s===side?on:isFolded(saved,s));saved.collapsed=folded;return saved;}
const FOLD_NAMES={left:['Scene','T'],right:['Properties panel','N'],agent:['Agent terminal','Ctrl+`']};
// The collapsed Agent strip repeats the header state chip; a pending approval (carried by the top-bar toggle) wins.
function mirrorAgentState(){
  const chip=$('agentStripState'),state=$('agentState'),toggle=$('toggleAgent');
  const draw=()=>{const pending=toggle.dataset.pending==='true';chip.textContent=pending?'approval waiting':state.textContent;chip.dataset.tone=pending?'pending':state.dataset.tone||'';};
  new MutationObserver(draw).observe(state,{childList:true,characterData:true,subtree:true,attributes:true,attributeFilter:['data-tone']});
  new MutationObserver(draw).observe(toggle,{attributes:true,attributeFilter:['data-pending']});draw();
}
export function hydrateIcons(root=document){for(const b of root.querySelectorAll('[data-icon]'))if(!b.dataset.iconDone){b.insertAdjacentHTML('afterbegin',icon(b.dataset.icon));b.dataset.iconDone='1';}}
// Personal layout only (side widths, collapsed columns); never written to the project or a checkpoint.
// Returns {fold(side, on?)}: T / N / Ctrl+` and the splitter triangles; a no-op in the narrow (drawer) layouts.
export function setupWorkspace() {
  hydrateIcons();
  const saved=readLayout();
  const apply=()=>{for(const side of SIDES)document.documentElement.style.setProperty('--'+side,clampWidth(side,saved[side])+'px');};apply();
  for(const handle of document.querySelectorAll('[data-resize]')) {
    const side=handle.dataset.resize,panel=side==='left'?handle.previousElementSibling:handle.nextElementSibling;let dragging=false;
    handle.onpointerdown=e=>{dragging=true;handle.setPointerCapture(e.pointerId);handle.classList.add('drag');};
    handle.onpointermove=e=>{if(!dragging)return;saved[side]=dragWidth(side,panel.getBoundingClientRect(),e.clientX);apply();};
    handle.onpointerup=()=>{dragging=false;handle.classList.remove('drag');writeLayout(saved);};
    handle.onkeydown=e=>{if(!['ArrowLeft','ArrowRight'].includes(e.key))return;e.preventDefault();const grow=(e.key==='ArrowRight')===(side==='left');saved[side]=(saved[side]||DEFAULTS[side])+(grow?10:-10);apply();writeLayout(saved);};
  }
  const drawFolds=()=>{for(const side of SIDES){
    const on=isFolded(saved,side),[name,key]=FOLD_NAMES[side],button=document.querySelector(`[data-panel-fold=${side}]`);
    document.body.classList.toggle(side+'-collapsed',on);button.setAttribute('aria-expanded',String(!on));button.title=(on?'Expand':'Collapse')+name+' ('+key+')';button.setAttribute('aria-label',button.title);
  }};
  const fold=(side,on=!isFolded(saved,side))=>{if(matchMedia('(max-width:960px)').matches||(side==='agent'&&!document.body.classList.contains('agent-open')))return;setFolded(saved,side,on);drawFolds();writeLayout(saved);};
  drawFolds();mirrorAgentState();
  for(const button of document.querySelectorAll('[data-panel-fold]'))button.onclick=()=>fold(button.dataset.panelFold);
  // A click anywhere on a strip restores its column; an inspector tab label also selects that tab (setupTabs).
  for(const strip of document.querySelectorAll('[data-strip]'))strip.addEventListener('click',()=>fold(strip.dataset.strip,false));
  $('resetLayout').onclick=()=>{for(const side of SIDES)delete saved[side];delete saved.collapsed;apply();drawFolds();try{localStorage.removeItem(LAYOUT_KEY);}catch{}};
  $('toggleLeft').onclick=()=>document.body.classList.toggle('left-open');
  $('toggleRight').onclick=()=>document.body.classList.toggle('right-open');
  return {fold};
}
export function setupTabs(changed=()=>{}) {
  const tabs=[...document.querySelectorAll('[data-tab]')];
  const show=name=>{for(const t of tabs){const on=t.dataset.tab===name;t.classList.toggle('on',on);t.setAttribute('aria-selected',String(on));}for(const body of document.querySelectorAll('[data-tab-body]'))body.hidden=body.dataset.tabBody!==name;changed(name);};
  for(const t of tabs)t.onclick=()=>show(t.dataset.tab);
  return show;
}
const KIND_ICON={robot:'robot',rigid:'cube',deformable:'soft',static:'box',entity:'box',camera:'camera'};
const KIND_LABEL={robot:'Robot arm',rigid:'Rigid',deformable:'Soft',static:'Static',camera:'Camera'};
const TARGET_ICON={tcp:'tcp',rigid:'spring',region:'region',static:'move'};
// Outliner: entity rows (type icon, kind label, visibility) with their operable targets beneath.
// status(item) -> [className, text] | null drives the small state dot; filter is 'all' | 'editable' | 'active'.
export function renderTree(items, selected, hidden, choose, toggle, {filter='all', status=()=>null, collapsed=new Set(), collapse=()=>{}, cameraHidden=new Set()}={}) {
  const root=$('tree'),query=$('search').value.trim().toLowerCase();root.replaceChildren();
  const groups=new Map();for(const item of items){const key=JSON.stringify([item.ref.kind==='camera'?'camera':'entity',item.ref.entity]);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(item);}
  let shown=0;
  for(const [group,entries] of groups) {
    const name=entries[0].ref.entity,kinds=new Set(entries.map(i=>i.ref.kind)),kind=kinds.has('camera')?'camera':kinds.has('tcp')?'robot':kinds.has('region')?'deformable':kinds.has('rigid')?'rigid':kinds.has('static')?'static':'entity';
    const targets=entries.filter(i=>!['entity','camera'].includes(i.ref.kind)).filter(i=>filter==='all'||(filter==='editable'&&i.adapter.tools.length&&!i.data?.fixed)||(filter==='active'&&i.constraint?.active));
    if(filter!=='all'&&!targets.length)continue;
    if(query&&!name.toLowerCase().includes(query)&&!targets.some(i=>i.label.toLowerCase().includes(query)))continue;
    shown++;
    const entityKey=entries.find(i=>i.ref.kind==='entity')?.key??entries[0].key,closed=collapsed.has(group),off=(kind==='camera'?cameraHidden:hidden).has(name);
    const row=document.createElement('div');row.className='tree-entity'+(entries.some(i=>i.key===selected&&['entity','camera'].includes(i.ref.kind))?' selected':'')+(closed?' closed':'');row.setAttribute('role','treeitem');row.setAttribute('aria-expanded',String(!closed));row.dataset.kind=kind;
    const caret=document.createElement('button');caret.className='caret';caret.type='button';caret.innerHTML=targets.length?icon('chev'):'';caret.setAttribute('aria-label',(closed?'Expand ':'Collapse ')+name);caret.disabled=!targets.length;caret.onclick=()=>collapse(group);
    const title=document.createElement('button');title.type='button';title.className='entity';title.innerHTML=icon(KIND_ICON[kind]);const label=document.createElement('span');label.textContent=name;title.append(label);title.title=name;title.onclick=()=>choose(entityKey);
    const chip=document.createElement('span');chip.className='chip';chip.textContent=KIND_LABEL[kind]||'Entity';
    const eye=document.createElement('button');eye.type='button';eye.className='eye'+(off?' off':'');eye.innerHTML=icon(off?'hidden':'eye');eye.title=off?'View '+name:'Hide '+name;eye.setAttribute('aria-label',eye.title);eye.onclick=()=>toggle(name,kind);
    row.append(caret,title,chip,eye);root.append(row);
    if(closed)continue;
    for(const item of targets) {
      const b=document.createElement('button');b.type='button';b.className='tree-target';b.dataset.key=item.key;b.title=item.label;b.setAttribute('aria-pressed',String(item.key===selected));
      b.innerHTML=icon(item.data?.fixed?'anchor':TARGET_ICON[item.ref.kind]||'centre');const short=item.label.startsWith(name+' / ')?item.label.slice(name.length+3):item.label;
      // The entity prefix stays in the text (visually hidden) so the full target name is what is read and matched.
      const prefix=document.createElement('span');prefix.className='sr-only';prefix.textContent=item.label.slice(0,item.label.length-short.length);const text=document.createElement('span');text.textContent=short;b.append(prefix,text);
      const s=status(item);if(s){const dot=document.createElement('span');dot.className='dot '+s[0];dot.title=s[1];dot.setAttribute('aria-label',s[1]);b.append(dot);}
      b.onclick=()=>choose(item.key);root.append(b);
    }
  }
  $('entityCount').textContent=groups.size+' entities';
  if(!shown){const empty=document.createElement('p');empty.className='faint pad';empty.textContent=groups.size?'No matching target':'Waiting for the scene';root.append(empty);}
}
export function poseText(pose) {return pose?`${pose.slice(0,3).map(v=>v.toFixed(5)).join(', ')} m\nxyzw: ${pose.slice(3).map(v=>v.toFixed(4)).join(', ')}`:'—';}
export function runAction(text, actions) {
  const [name,...args]=text.trim().split(/\s+/);
  if(!Object.hasOwn(actions,name))throw Error('Unknown command. Available: '+Object.keys(actions).join(', '));
  return actions[name](args);
}
