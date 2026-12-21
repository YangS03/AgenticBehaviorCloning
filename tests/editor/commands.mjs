// Generate the same explicit target sequence through the production controller and adapters.
import fs from 'node:fs';
import { InteractionController } from '../../src/ars/front/editor/web/interaction/controller.mjs';
import { tcpAdapter, rigidAdapter, regionAdapter } from '../../src/ars/front/editor/web/interaction/targets/adapters.mjs';
const input=JSON.parse(fs.readFileSync(process.argv[2],'utf8')),commands=[];
const adapter=input.kind==='tcp'?tcpAdapter(input.descriptor):input.kind==='rigid'?rigidAdapter(input.descriptor):regionAdapter(input.descriptor,()=>4);
const c=new InteractionController({submit:(command)=>commands.push(command),cancel:()=>{}});c.controlled=true;
const key=c.register({session:'test',generation:0,world:0,kind:input.kind,entity:'test',sub:'test'},adapter,'test');c.publish(key,{actual:input.actual});c.select(key);c.begin('numeric');c.update(input.target);c.end({explicit:true});
fs.writeFileSync(process.argv[3],JSON.stringify(commands));
