// One-shot controls use the same ready barrier as interactive drags.
export function checkpointAction(request,action,transactionId,done) {
  request('interaction_begin',{transaction_id:transactionId,action},ready=>{
    if(ready.status!=='APPLIED'||!ready.data?.ready){done(ready);return;}
    request('interaction_update',{transaction_id:transactionId,sequence:0,action},applied=>{
      request(applied.status==='APPLIED'?'interaction_end':'interaction_abort',{transaction_id:transactionId},ended=>{
        done(ended.status==='APPLIED'?applied:ended);
      });
    });
  });
}
