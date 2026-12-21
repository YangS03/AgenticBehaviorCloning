"""Real TCP/WS regression for a worker running reply arriving after 30 s."""
import asyncio,json,socketserver,threading,time,unittest
from pathlib import Path
from unittest import mock
import aiohttp
from aiohttp import web
from ars.front.editor import server as editor_server
from ars.front.editor.server import AttachedStartup, create_app

class Peer(socketserver.StreamRequestHandler):
    def send(self,v):self.wfile.write(json.dumps(v).encode()+b'\n');self.wfile.flush()
    def handle(self):
        try:
            json.loads(self.rfile.readline());self.send({'status':'CONNECTED','client_id':'c'})
            while raw:=self.rfile.readline():
                v=json.loads(raw);kind=v['kind']
                if kind in ('scene','manifest'):result={'status':'READY','data':{}}
                elif kind=='display':
                    # State push long-polls with `after`; this peer publishes once and then stays idle.
                    if v.get('payload',{}).get('after'):time.sleep(v['payload']['timeout_s']);result={'status':'UNCHANGED','publish_seq':1}
                    else:result={'status':'READY','data':{'generation':0,'step':0},'publish_seq':1}
                elif kind=='command':
                    self.server.ids.append(v['command']['request_id'])
                    if len(self.server.ids)==1:
                        time.sleep(30.2)
                        result=dict(status='RUNNING',request_id=v['command']['request_id'],running_s=30.2,progress=100)
                    else:result={'status':'APPLIED','request_id':v['command']['request_id']}
                else:result={'status':'ACQUIRED'}
                self.send({'id':v['id'],'session_id':'s','result':result})
        except (OSError,ValueError):pass

class SlowPeer(Peer):
    """The first command's reply comes after the page socket timeout (a stalled owner thread); later ones at once."""
    def handle(self):
        try:
            json.loads(self.rfile.readline());self.send({'status':'CONNECTED','client_id':'c'})
            while raw:=self.rfile.readline():
                v=json.loads(raw);kind=v['kind']
                if kind in ('scene','manifest'):result={'status':'READY','data':{}}
                elif kind=='display':
                    if v.get('payload',{}).get('after'):time.sleep(v['payload']['timeout_s']);result={'status':'UNCHANGED','publish_seq':1}
                    else:result={'status':'READY','data':{'generation':0,'step':0},'publish_seq':1}
                elif kind=='command':
                    self.server.ids.append(v['command']['name'])
                    if len(self.server.ids)==1:time.sleep(1.)
                    result={'status':'APPLIED','request_id':v['command']['request_id']}
                elif kind=='release':result={'status':'RELEASED'}
                else:result={'status':'ACQUIRED'}
                self.send({'id':v['id'],'session_id':'s','result':result})
        except (OSError,ValueError):pass

async def page(http,port):
    """A lease page as the pipeline runs it: hello, then acquire."""
    ws=await http.ws_connect(f'http://127.0.0.1:{port}/ws')
    await ws.send_json({'schema':'ars.editor-hello.v2'})
    while (await ws.receive_json())['type']!='hello':pass
    await ws.send_json({'schema':'ars.editor-request.v1','id':'lease','session_id':'s','kind':'acquire'})
    while (value:=await ws.receive_json())['type']!='result':pass
    assert value['result']['status']=='ACQUIRED',value
    return ws

class Deadline(unittest.IsolatedAsyncioTestCase):
    async def test_agent_write_after_a_closed_lease_connection_goes_through_the_reacquired_page(self):
        server=socketserver.ThreadingTCPServer(('127.0.0.1',0),SlowPeer)
        server.daemon_threads=True;server.ids=[]
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        access={'schema':'ars.worker-access.v1','host':'127.0.0.1','port':server.server_address[1],'session_id':'s','token':'t'}
        startup=AttachedStartup(access,'s')
        with mock.patch.object(editor_server,'PAGE_SOCKET_S',.3):
            runner=web.AppRunner(create_app(Path('.'),startup))
            await runner.setup();site=web.TCPSite(runner,'127.0.0.1',0);await site.start()
            port=site._server.sockets[0].getsockname()[1]
            try:
                async with aiohttp.ClientSession() as http:
                    first=await page(http,port)
                    with self.assertRaises(TimeoutError):await startup.episode.pause({'generation':0})
                    async def reconnect():  # the pipeline's lease page reconnects when its socket closes
                        async with asyncio.timeout(10):
                            while (await first.receive()).type not in (aiohttp.WSMsgType.CLOSE,aiohttp.WSMsgType.CLOSED,aiohttp.WSMsgType.CLOSING):pass
                        return await page(http,port)
                    again=asyncio.create_task(reconnect())
                    async with asyncio.timeout(15):await startup.episode.pause({'generation':0})
                    second=await again
                    self.assertTrue(first.closed);self.assertFalse(second.closed)
                    self.assertEqual(server.ids,['pause','pause'])
                    await second.close()
            finally:
                await runner.cleanup();await asyncio.to_thread(server.shutdown);server.server_close()

    async def test_running_reply_preserves_connection_and_business_id(self):
        server=socketserver.ThreadingTCPServer(('127.0.0.1',0),Peer)
        server.daemon_threads=True;server.ids=[]
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        access={'schema':'ars.worker-access.v1','host':'127.0.0.1','port':server.server_address[1],'session_id':'s','token':'t'}
        runner=web.AppRunner(create_app(Path('.'),AttachedStartup(access,'s')))
        await runner.setup();site=web.TCPSite(runner,'127.0.0.1',0);await site.start()
        port=site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as http:
                async with http.ws_connect(f'http://127.0.0.1:{port}/ws') as ws:
                    await ws.send_json({'schema':'ars.editor-hello.v2'})
                    self.assertEqual((await ws.receive_json())['type'],'startup')
                    self.assertEqual((await ws.receive_json())['type'],'hello')
                    envelope={'schema':'ars.editor-request.v1','id':'same-envelope','session_id':'s','kind':'command',
                        'command':{'schema':'ars.command.v1','request_id':'same-business-id','generation':0,'name':'step','payload':{'count':1}}}
                    for expected in ['RUNNING','APPLIED']:
                        await ws.send_json(envelope)
                        async with asyncio.timeout(40):
                            while True:
                                msg=await ws.receive()
                                self.assertEqual(msg.type,aiohttp.WSMsgType.TEXT,str(msg))
                                value=json.loads(msg.data)
                                if value['type']=='result':break
                        self.assertEqual(value['id'],'same-envelope')
                        self.assertEqual(value['result']['status'],expected,value)
                    self.assertFalse(ws.closed)
                    self.assertEqual(server.ids,['same-business-id']*2)
        finally:
            await runner.cleanup();await asyncio.to_thread(server.shutdown);server.server_close()

if __name__=='__main__':unittest.main()
