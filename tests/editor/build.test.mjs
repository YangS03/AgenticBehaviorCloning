import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
test('packaged entry has no nested exports or undeclared local module requests',()=>{
  const source=fs.readFileSync(new URL('../../src/ars/front/editor/web/app.js',import.meta.url),'utf8');
  const script=source.replace(/^import .*;\r?$/gm,'');
  assert.doesNotThrow(()=>new vm.Script(script));
  assert(!/^\s*export /m.test(source));
  assert(!/from ['"]\.\//.test(source));
});

// Simulate checkout line endings in memory without creating build artifacts.
function checkCheckout(style, changeEntry=false) {
  const builder=fileURLToPath(new URL('../../src/ars/front/editor/web/tools/build.mjs',import.meta.url));
  const code=fs.readFileSync(builder,'utf8').replace(/^import .*;\r?$/gm,'')
    .replace('fileURLToPath(import.meta.url)',JSON.stringify(builder));
  let reads=0;
  const checkout={
    existsSync:fs.existsSync,
    readFileSync(file) {
      let value=fs.readFileSync(file,'utf8').replace(/\r\n/g,'\n');
      if(changeEntry&&path.basename(file)==='main.mjs')value+='\nconsole.log("changed candidate");\n';
      return style==='crlf'||style==='mixed'&&++reads%2 ? value.replace(/\n/g,'\r\n') : value;
    },
    writeFileSync() {throw Error('Check mode must not write artifacts');}
  };
  vm.runInNewContext(code,{fs:checkout,path,process:{argv:['--check']}});
}
for(const style of ['lf','crlf','mixed']) {
  test('build check accepts '+style+' checkout line endings',()=>assert.doesNotThrow(()=>checkCheckout(style)));
  test('build check rejects substantive changes with '+style+' line endings',()=>assert.throws(()=>checkCheckout(style,true),/app.js differs from source modules/));
}
