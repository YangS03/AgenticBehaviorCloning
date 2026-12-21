// A cache of worker-owned history. It never creates or merges undo nodes.
export class OperationHistory {
  constructor(){this.state=null;}
  accept(receipt){
    if(receipt.status!== 'APPLIED'||receipt.data?.schema!=='ars.control-history.v1')return false;
    if(this.state?.session===receipt.data.session&&this.state.version>receipt.data.version)return false;
    this.state=structuredClone(receipt.data);return true;
  }
  clear(){this.state=null;}
}

// When to fetch worker history. The worker publishes `history_version` in every state, so a fetch happens only when
// it differs from the cached version, and never while an interaction is open (each update bumps the version).
// Without a published version it falls back to a slow poll. Returns null (nothing to do), 0 (fetch now) or the
// delay in ms before checking again.
export const HISTORY_MIN_INTERVAL_MS=500,HISTORY_FALLBACK_INTERVAL_MS=2000;
export function historyFetchDelay({cached,published,pending,busy,last,now}){
  if(pending)return null;
  const unknown=published===undefined||published===null;
  if(!unknown&&cached===published)return null;
  const gap=unknown?HISTORY_FALLBACK_INTERVAL_MS:HISTORY_MIN_INTERVAL_MS;
  if(busy)return gap;
  const wait=last+gap-now;return wait>0?wait:0;
}

export function historyText(history){
  if(!history?.records.length)return 'None';
  const actions={tcp_target:'Arm target',actuators:'Actuator target',targets:'Joint target',rigid_drag:'Rigid-body spring target',move_particles:'Region target',pin_particles:'Create region constraint',release_particles:'Release region constraint',static_position:'Static position'};
  return history.records.map(record=>{
    const path=history.mode==='checkpoint'?history.checkpoint_path:history.path;
    const index=path.indexOf(record.id);
    const status=!record.changed?'No change':index<0?'Inactive branch':index>=(history.mode==='checkpoint'?path.length:history.cursor)?'Undone':'Applied';
    return `${record.target.entity} · ${actions[record.action]||record.action} · ${status}${record.status==='INTERRUPTED'?' · kept after the interruption':''}`;
  }).join('\n');
}
