// Immutable manifest/resource consumer. All asynchronous work belongs to one connection epoch.
export function hex(bytes) {return Array.from(new Uint8Array(bytes),n=>n.toString(16).padStart(2,'0')).join('');}
export function hash(buffer) {return crypto.subtle.digest('SHA-256',buffer).then(hex);}
export class SceneLoader {
  constructor({current, fetcher=(...args)=>fetch(...args), changed=()=>{}}) {
    Object.assign(this,{current,fetcher,changed});this.abort=new AbortController();
    this.retryResources=new Set();this.cache=new Map();this.queue=[];this.active=0;this.reserved=0;this.loadedBytes=0;this.downloads=0;this.closed=false;
  }
  check() {if(this.closed||!this.current())throw Error('STALE_LOAD');}
  close() {this.closed=true;this.abort.abort();for(const job of this.queue)job.reject(Error('STALE_LOAD'));this.queue=[];this.cache.clear();this.reserved=0;}
  async bytes(url,expected,reload=false) {
    this.check();const timeout=AbortSignal.timeout(30000),signal=AbortSignal.any([this.abort.signal,timeout]);
    const response=await this.fetcher(url,{signal,cache:reload?'reload':'default'});
    if(!response.ok)throw Error('RESOURCE_HTTP_'+response.status);
    const length=response.headers.get('Content-Length');
    if(length!==null&&Number(length)!==expected)throw Error('RESOURCE_LENGTH_MISMATCH');
    const reader=response.body.getReader(),out=new Uint8Array(expected);let offset=0;
    try {while(true){const {value,done}=await reader.read();this.check();if(done)break;if(offset+value.length>expected)throw Error('RESOURCE_LIMIT_EXCEEDED');out.set(value,offset);offset+=value.length;}}
    catch(error){await reader.cancel().catch(()=>{});throw error;}
    if(offset!==expected)throw Error('RESOURCE_TRUNCATED');return out;
  }
  async manifest(root,session) {
    if(root.schema!=='ars.visual-manifest.v2'||root.session_id!==session)throw Error('MANIFEST_VERSION_OR_IDENTITY');
    const b=root.budgets;
    for(const [key,max] of Object.entries({page_bytes:131072,manifest_bytes:33554432,resource_bytes:134217728,resource_chunk_bytes:1048576,browser_cache_bytes:201326592,browser_download_concurrency:4}))
      if(!Number.isSafeInteger(b[key])||b[key]<1||b[key]>max)throw Error('UNSUPPORTED_LOAD_BUDGET');
    this.root=root;this.base='/manifest/'+encodeURIComponent(root.manifest_id);this.budgets=b;
    const desc={...root.header};for(const [key,type] of Object.entries(root.sections))desc[key]=type==='dict'?{}:[];
    let total=0;
    for(let i=0;i<root.pages.length;i++) {
      const info=root.pages[i];if(info.index!==i||info.bytes>b.page_bytes||info.bytes<1)throw Error('MANIFEST_PAGE_LIMIT');
      total+=info.bytes;if(total>b.manifest_bytes)throw Error('MANIFEST_LIMIT');
      const raw=await this.bytes(this.base+'/pages/'+i,info.bytes);if(await hash(raw)!==info.sha256)throw Error('MANIFEST_HASH');this.check();
      const page=JSON.parse(new TextDecoder('utf-8',{fatal:true}).decode(raw));
      if(page.schema!=='ars.visual-page.v2'||page.index!==i||page.manifest_id!==root.manifest_id)throw Error('MANIFEST_IDENTITY');
      for(const item of page.records) {
        if(!Object.hasOwn(root.sections,item.section))throw Error('MANIFEST_SECTION');
        if(root.sections[item.section]==='dict'){
          if(['__proto__','constructor','prototype'].includes(item.key)||Object.hasOwn(desc[item.section],item.key))throw Error('MANIFEST_DUPLICATE');
          desc[item.section][item.key]=item.value;
        }else desc[item.section].push(item.value);
      }
      this.changed({phase:'manifest',completed:i+1,total:root.pages.length});
    }
    this.resources=desc.resources;delete desc.resources;
    for(const d of desc.deformables||[])for(const selection of d.sets){selection.indices_resource=selection.indices;selection.indices=new Uint32Array(0);}
    this.check();return desc;
  }
  get(meta) {
    this.check();
    if(!meta||meta.encoding!=='raw-le'||!['<f4','<u4'].includes(meta.dtype)||!Array.isArray(meta.shape)||meta.shape.some(n=>!Number.isSafeInteger(n)||n<0)||!Number.isSafeInteger(meta.bytes)||meta.bytes!==meta.shape.reduce((a,b)=>a*b,4)||meta.bytes>this.budgets.resource_bytes||!/^[0-9a-f]{64}$/.test(meta.resource_id)||JSON.stringify(meta)!==JSON.stringify(this.resources[meta.resource_id]))return Promise.reject(Error('RESOURCE_METADATA'));
    if(this.cache.has(meta.resource_id))return this.cache.get(meta.resource_id);
    const promise=new Promise((resolve,reject)=>{this.queue.push({meta,resolve,reject});});
    this.cache.set(meta.resource_id,promise);this.pump();return promise;
  }
  pump() {
    while(!this.closed&&this.active<this.budgets.browser_download_concurrency&&this.queue.length){
      const job=this.queue.shift();this.active++;
      this.download(job.meta).then(job.resolve,error=>{this.cache.delete(job.meta.resource_id);this.retryResources.add(job.meta.resource_id);job.reject(error);}).finally(()=>{this.active--;this.pump();});
    }
  }
  async download(meta) {
    if(this.reserved+meta.bytes>this.budgets.browser_cache_bytes)throw Error('BROWSER_RESOURCE_BUDGET');
    this.reserved+=meta.bytes;let success=false;
    try {
      const out=new Uint8Array(meta.bytes),chunk=this.budgets.resource_chunk_bytes;
      for(let offset=0;offset<meta.bytes;offset+=chunk){
        const raw=await this.bytes(this.base+'/resources/'+meta.resource_id+'?offset='+offset,Math.min(chunk,meta.bytes-offset),this.retryResources.has(meta.resource_id));
        this.check();out.set(raw,offset);this.loadedBytes+=raw.length;this.downloads++;
        this.changed({phase:'resources',bytes:this.loadedBytes,active:this.active,reserved:this.reserved});
      }
      if(await hash(out)!==meta.sha256)throw Error('RESOURCE_HASH_MISMATCH');this.check();success=true;return out.buffer;
    }finally{if(!success&&!this.closed)this.reserved-=meta.bytes;}
  }
}

