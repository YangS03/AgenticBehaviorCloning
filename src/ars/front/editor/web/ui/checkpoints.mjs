export function capabilityDetails(capability) {
  if(!capability)return 'Run capabilities: query running, or no result for the current run yet';
  const reasons=(capability.issues||[]).map(i=>`${i.owner}.${i.field}: ${i.reason}`).join('; ');
  return [`State completeness: ${capability.complete?'record complete':'incomplete / not built and verified yet'}`,
    `Resume level: ${capability.continuation||'not qualified'}; a working feature is not a numerical qualification`,
    `Restore scope: ${Object.entries(capability.scopes||{}).map(([k,v])=>`${k}=${v?'supported':'not available'}`).join('; ')||'not verified yet'}`,
    `Assets: ${capability.asset_policy||'not provided'}`,
    `Performance: ${capability.performance?.status||'not qualified'}; deployment: ${capability.deployment?.default_installation||'not checked'}`,
    `Export: ${capability.export?.coverage||'not provided'}; continuous frames and 3D playback of history are not covered`,
    `Blocked by: ${reasons||'The component check found nothing blocking; numerical, scale and lifecycle qualification need their own evidence'}`,
    `Run: ${capability.run?.run_id||'not provided'}; generation=${capability.generation??'unknown'}`].join('\n');
}
export function checkpointDetails(row,capability=null) {
  if(!row)return 'No checkpoint selected; the 3D viewport always shows the current run.\n'+capabilityDetails(capability);
  const identity=row.identity||{};
  return [`Read-only view: step ${row.step} · ${row.checkpoint_id}`,
    `Branch: ${row.branch} · edit: ${row.transaction_id}`,
    `Configuration: ${identity.config||'not provided'}\nDevice / mode: ${identity.device||'unknown'} / ${identity.graph?'actual graph':'eager'}`,
    ...(capability?[]:[`State completeness: the file declares ${row.fields??0} fields; the qualification report is not published through the API`,
    'Resume level: not published through the API; STRICT/TOLERANCE cannot be inferred from being enabled',
    'Restore scope: not published through the API; the file index is no evidence for a cold instance or a new process',
    'Performance: not published through the API\nDeployment: not published through the API\nBlocked by: no qualification diagnosis for the current candidate']),
    ...(capability?[capabilityDetails(capability)]:[]),
    'This page has not checked the checkpoint data. On restore the backend checks completeness, origin and compatibility.',
    'Browsing is read-only and restores no physics; the 3D viewport still shows the current run.'].join('\n');
}
export function renderCheckpointHistory(model,$,{enabled,canRestore,canExport,liveStep,capability=null}) {
  $('checkpointPanel').hidden=!enabled;
  const list=$('checkpointList'),signature=model.items.map(row=>row.checkpoint_id).join(',');
  if(list.dataset.signature!==signature){list.replaceChildren();for(const row of model.items){const o=document.createElement('option');o.value=row.path;o.textContent=`Step ${row.step} · ${row.transaction_id}`;list.append(o);}list.dataset.signature=signature;}
  list.value=model.selected?.path||'';
  const branches=$('checkpointBranches'),branchSignature=[...model.known].sort().join(',');
  if(branches.dataset.signature!==branchSignature){branches.replaceChildren();for(const id of [...model.known].sort()){const o=document.createElement('option');o.value=id;branches.append(o);}branches.dataset.signature=branchSignature;}
  $('checkpointQueryStatus').textContent=model.pending?'Reading the saved index…':model.error||`Current run: step ${liveStep??'—'}; branch shown: ${model.branch||'Not read yet'}; this page ${model.items.length} items`;
  $('checkpointDetails').textContent=checkpointDetails(model.selected,capability);
  $('checkpointPrevious').disabled=!enabled||model.pending||!model.previous.length;
  $('checkpointNext').disabled=!enabled||model.pending||model.next===null;
  $('checkpointRefresh').disabled=!enabled||model.pending;
  $('restoreCheckpoint').disabled=!canRestore||model.pending||!model.selected||Boolean(model.error);
  $('checkpointExport').disabled=!canExport||model.pending||!model.branch||Boolean(model.error);
}
