// A bounded page of the existing durable index. Selection never writes physics.
export class CheckpointHistory {
  constructor(request,changed=()=>{}) {this.request=request;this.changed=changed;this.serial=0;this.reset();}
  reset() {this.serial++;this.pending=false;this.loaded=false;this.items=[];this.cursor=null;this.previous=[];this.next=null;this.branch=null;this.known=new Set();this.start=0;this.end=null;this.selected=null;this.error='';}
  remember(history) {for(const row of [...(history?.records||[]),...(history?.active?[history.active]:[])])if(row.checkpoint?.branch)this.known.add(row.checkpoint.branch);}
  load({branch=null,start=0,end=null,cursor=null,previous=[]}={}) {
    if(!Number.isSafeInteger(start)||start<0||(end!==null&&(!Number.isSafeInteger(end)||end<start))){this.serial++;this.pending=false;this.items=[];this.selected=null;this.next=null;this.previous=[];this.error='Enter a valid control step range';this.changed();throw Error(this.error);}
    const serial=++this.serial;this.pending=true;this.loaded=true;this.items=[];this.selected=null;this.error='';this.next=null;
    this.branch=branch;this.start=start;this.end=end;this.cursor=cursor;this.previous=[...previous];this.changed();
    this.request({branch,limit:50,cursor,start_step:start,end_step:end},receipt=>{
      if(serial!==this.serial)return;
      this.pending=false;
      const page=receipt.data;
      if(receipt.status!=='APPLIED'||page?.schema!=='ars.checkpoint-page.v2'||(branch!==null&&page.branch!==branch)){
        this.error=receipt.error||'The query of saved history failed or the branch does not match';this.changed();return;
      }
      this.branch=page.branch;this.known.add(page.branch);this.items=page.items;this.next=page.next_cursor;
      for(const row of this.items)this.known.add(row.branch);
      this.selected=this.items[0]||null;this.changed();
    });
  }
  page(direction) {
    if(this.pending)return;
    if(direction>0&&this.next!==null)this.load({branch:this.branch,start:this.start,end:this.end,cursor:this.next,previous:[...this.previous,this.cursor]});
    else if(direction<0&&this.previous.length)this.load({branch:this.branch,start:this.start,end:this.end,cursor:this.previous.at(-1),previous:this.previous.slice(0,-1)});
  }
  select(path) {this.selected=this.items.find(row=>row.path===path)||null;this.changed();}
  exportPayload() {if(this.pending||this.error||!this.branch)throw Error('First read a valid branch range');return {branch:this.branch,start_step:this.start,end_step:this.end};}
}
