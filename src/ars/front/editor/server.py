"""Loopback browser transport; physics and control remain in the existing worker."""
import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import threading
import uuid
import hashlib
from urllib.parse import urlsplit

from ars.app.runtime.session.worker_client import WorkerClient
from ars.base.contracts.protocol.visual import MAX_MESSAGE, REQUEST_SCHEMA, STATE_SCHEMA, validate_request
from ars.base.contracts.render.stream import STREAM_LIMITS, encode_frame

REQUEST_RATE=120    # commands per second per page; one request is in flight per page, so this only bounds a faulty page
STATE_WAIT_S=5.     # long-poll window of the state push; an idle worker answers UNCHANGED and the poll repeats
STATE_POLL_S=.1     # fallback for a worker without the `display` long-poll: poll its snapshot as before
LEASE_REGRANT_ORIGINS=frozenset({'agent'})  # scene reloads after which the old lease holder's page acquires again
OUTPUT_LIMIT=8388608
# A page's worker connection: the 30 s bus reply window plus a margin for a loaded host. 35 s was too thin: a RUNNING
# reply over 5 s late closed the lease holder's connection for good.
PAGE_SOCKET_S=90.
STATE_SILENT_S=30.  # a worker silent this long beyond the long-poll window is reported to the page as not answering
LEASE_RECOVER_S=10.  # how long an agent write waits for a dropped lease holder's page to acquire again


def create_app(editor_root,startup):
    # Access is loopback + local_only Host/Origin checks; there is no page token. Every page speaks
    # ars.editor-hello.v2 and waits for startup READY; tools attach to their own worker via AttachedStartup.
    from aiohttp import web, WSMsgType
    root=Path(editor_root).resolve()
    allowed={'/':'index.html','/app.js':'app.js','/style.css':'style.css',
             '/vendor/three.module.js':'vendor/three.module.js','/vendor/three.core.js':'vendor/three.core.js',
             '/vendor/OrbitControls.js':'vendor/OrbitControls.js','/vendor/TransformControls.js':'vendor/TransformControls.js'}
    connections=set();gate=asyncio.Lock();controller=None;clients={};pages={};reload_tasks=set()
    shutting_down=False
    resource_gate=asyncio.Semaphore(4)
    async def release_controller():
        nonlocal controller
        if controller is not None:
            with contextlib.suppress(OSError, RuntimeError):
                await asyncio.to_thread(clients[controller].exchange,'release')
            controller=None
    from ars.front.agent_terminal.session.mcp import local_only
    async def static(request):
        relative=allowed.get(request.path)
        if relative is None:raise web.HTTPNotFound()
        path=root/relative
        if not path.is_file():raise web.HTTPNotFound()
        return web.FileResponse(path)
    async def websocket(request):
        nonlocal controller
        if len(connections)>=8:raise web.HTTPServiceUnavailable(text='eight browser limit')
        ws=web.WebSocketResponse(max_msg_size=MAX_MESSAGE,heartbeat=15,compress=False)
        await ws.prepare(request);connections.add(ws)
        client=None;poller=None;pump=None;streaming=False;preparing=None;worker_access=None;lock=asyncio.Lock();send_lock=asyncio.Lock()
        async def send_text(text):
            # json.dumps escapes non-ASCII, so the character count is the byte count.
            if len(text)>OUTPUT_LIMIT:raise ValueError('DISPLAY_MESSAGE_LIMIT_EXCEEDED')
            async with send_lock:
                await asyncio.wait_for(ws.send_str(text),timeout=3)
        async def send(value):
            await send_text(json.dumps(value,separators=(',',':')))
        async def exchange(kind,command=None):
            async with gate:
                async with lock:return await asyncio.to_thread(client.exchange,kind,command)
        try:
            hello=await asyncio.wait_for(ws.receive_json(),10)
            if isinstance(hello,dict) and hello.get('schema')!='ars.editor-hello.v2':
                await send({'type':'error','status':'REJECTED','code':'PROTOCOL_UNSUPPORTED','error':'unsupported editor protocol'});return ws
            # legacy clients may still send a 'token' field; it is ignored. state_hz caps the state push (headless clients).
            if not isinstance(hello,dict) or not set(hello)<={'schema','token','state_hz'} or (
                    'state_hz' in hello and (type(hello['state_hz']) not in (int,float) or not hello['state_hz']>0)):
                await send({'type':'error','status':'REJECTED','error':'invalid editor hello'});return ws
            while startup.snapshot()['status'] not in {'READY','FAILED','CANCELLED'}:
                await send({'type':'startup',**startup.snapshot()})
                try:
                    pending=await ws.receive(timeout=.25)
                    if pending.type in {WSMsgType.CLOSE,WSMsgType.CLOSED,WSMsgType.ERROR}:return ws
                    if pending.type==WSMsgType.TEXT:await send({'type':'error','status':'NOT_READY','error':'startup is not ready'})
                except asyncio.TimeoutError:pass
            await send({'type':'startup',**startup.snapshot()})
            if startup.snapshot()['status']!='READY':return ws
            async with gate:
                active_owner=startup.owner
                worker_access=active_owner.access
                client=await asyncio.to_thread(WorkerClient,worker_access,timeout=PAGE_SOCKET_S)
                clients[ws]=client
                scene=await asyncio.to_thread(client.exchange,'manifest')
                # Runtime capabilities and current static poses are owned by the worker.
            if scene.get('status')!='READY':raise ValueError(str(scene))
            async def refresh_manifest():
                from ars.app.runtime.session.visual_resources import load_publication
                root, resources = await asyncio.to_thread(load_publication,worker_access,startup.context.cache)
                if startup.owner is active_owner:
                    startup.manifest,startup.resources = root,resources
                return root
            displayed_manifest = scene['data'].get('manifest_id')
            if displayed_manifest is not None and startup.manifest is not None and displayed_manifest != startup.manifest['manifest_id']:
                scene['data'] = await refresh_manifest()
                displayed_manifest = scene['data']['manifest_id']
            await send({'type':'hello','session_id':client.session_id,'client_id':client.client_id,'manifest':scene['data']})
            pages[ws]=send  # scene reload progress and scene_changed go to every ready page
            async def display():
                nonlocal displayed_manifest
                # State push: a dedicated worker connection long-polls the next publish (`display` with `after`) on
                # its own thread, outside the command gate and lock, and encodes it there once. Each publish (step or
                # command, also while paused) is pushed at once, or at most state_hz times a second when the hello
                # asks; a slow page skips straight to the newest publish.
                # A worker without the long-poll rejects the payload (or omits publish_seq): poll its snapshot instead.
                loop=asyncio.get_running_loop();watch=None
                executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='ars-state-push')
                def wait(after,legacy):
                    result=watch.exchange('display') if legacy else watch.exchange('display',None,{'after':after,'timeout_s':STATE_WAIT_S})
                    if result.get('status')=='READY':
                        published={'type':'state','schema':STATE_SCHEMA,'session_id':watch.session_id,'state':result.pop('data')}
                        result['manifest_id']=published['state'].get('visual_manifest_id')
                        active_owner.published_sample=published
                        result['text']=json.dumps(published,separators=(',',':'))
                    return result
                try:
                    watch=await loop.run_in_executor(executor,lambda:WorkerClient(worker_access,timeout=STATE_WAIT_S+STATE_SILENT_S))
                    after=0;last=None;legacy=False
                    while not ws.closed:
                        result=await loop.run_in_executor(executor,wait,after,legacy)
                        status=result.get('status')
                        if not legacy and after==0 and (status=='REJECTED' or status=='READY' and 'publish_seq' not in result):
                            legacy=True;continue
                        if status=='UNCHANGED':continue
                        if status!='READY':raise RuntimeError(str(result))
                        if not legacy:after=result['publish_seq']
                        # The worker publishes read-only state; pushing never records or advances physics.
                        mid = result.get('manifest_id')
                        if mid and mid != displayed_manifest:
                            root = await refresh_manifest()
                            if root['manifest_id'] != mid:
                                continue
                            await send(dict(type='topology',session_id=client.session_id,manifest=root))
                            displayed_manifest = mid
                        if result['text']!=last:
                            await send_text(result['text']);last=result['text']
                        if legacy:await asyncio.sleep(STATE_POLL_S)
                        elif 'state_hz' in hello:await asyncio.sleep(1/hello['state_hz'])
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if isinstance(exc,TimeoutError) and not ws.closed:
                        # The worker process is alive but no thread of it answers: say so, a bare close explains nothing.
                        doing=preparing or {}
                        text=f'the simulation worker has not answered for {STATE_WAIT_S+STATE_SILENT_S:.0f} s'+(
                            f' (last step: {doing["renderer"]} {doing["stage"]})' if doing else '')+'; restart the editor'
                        print('ARS editor: '+text,file=sys.stderr,flush=True)
                        with contextlib.suppress(Exception):
                            await send({'type':'error','status':'WORKER_SILENT','error':text,'silent_s':STATE_WAIT_S+STATE_SILENT_S,
                                        'renderer':doing.get('renderer'),'stage':doing.get('stage')})
                    if not ws.closed:
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(ws.close(code=1011,message=b'worker or display connection lost'),5)
                finally:
                    # A socket shutdown does not interrupt a blocked read on Windows, and closing the stream waits for
                    # it, so the push thread closes its own client after the pending long-poll (<= STATE_WAIT_S).
                    if watch:executor.submit(watch.close)
                    executor.shutdown(wait=False)
            async def frames():
                # A second worker connection long-polls the newest frame so commands never wait behind it.
                nonlocal preparing
                pump_client=None
                try:
                    pump_client=await asyncio.to_thread(WorkerClient,worker_access,timeout=35.)
                    after=0
                    while not ws.closed and streaming:
                        result=await asyncio.to_thread(pump_client.exchange,'frame',None,{'after':after})
                        status=result.get('status')
                        preparing=result if status=='PREPARING' else None
                        if status=='READY':
                            header=dict(result['data']);jpeg=base64.b64decode(header.pop('jpeg'));after=header['frame_seq']
                            raw=encode_frame(header,jpeg)
                            async with send_lock:
                                await asyncio.wait_for(ws.send_bytes(raw),timeout=3)
                        elif status=='NO_STREAM':await asyncio.sleep(.05)
                        elif status=='PREPARING':
                            await send({'type':'render_stream','session_id':client.session_id,'status':'PREPARING',
                                        **{k:result.get(k) for k in ('renderer','stage','completed','total','elapsed_s')}})
                        elif status!='NO_FRAME':
                            await send({'type':'render_stream','session_id':client.session_id,'status':status,
                                        'code':result.get('code'),'error':result.get('error')})
                            return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if not ws.closed:
                        with contextlib.suppress(Exception):
                            await send({'type':'render_stream','session_id':client.session_id,'status':'DISCONNECTED','code':None,'error':str(exc)})
                finally:
                    if pump_client:await asyncio.to_thread(pump_client.close)
            poller=asyncio.create_task(display())
            window=time.monotonic();count=0;view_window=window;view_count=0
            async for msg in ws:
                if msg.type!=WSMsgType.TEXT:break
                rid=None
                try:
                    try:peek=json.loads(msg.data)
                    except ValueError:peek=None
                    if isinstance(peek,dict) and peek.get('kind')=='view':
                        # Views have their own budget so camera motion never starves commands.
                        if time.monotonic()-view_window>=1:view_window=time.monotonic();view_count=0
                        view_count+=1
                        if view_count>STREAM_LIMITS['view_rate']:raise ValueError('view rate exceeds 30 per second')
                    else:
                        if time.monotonic()-window>=1:window=time.monotonic();count=0
                        count+=1
                        if count>REQUEST_RATE:raise ValueError(f'request rate exceeds {REQUEST_RATE} per second')
                    value=json.loads(msg.data);rid=value.get('id') if isinstance(value,dict) else None
                    kind=validate_request(value,client.session_id)
                    if kind=='view':
                        async with lock:result=await asyncio.to_thread(client.exchange,'view',None,value['view'])
                        if result.get('status')=='ACCEPTED':
                            streaming=True
                            if pump is None or pump.done():pump=asyncio.create_task(frames())
                        elif result.get('status')=='RELEASED':streaming=False
                    elif kind=='scene_reload':
                        # Runs beside this page's requests; its receipt arrives as this request's result (if the page is
                        # still connected) and every page sees the progress events and scene_changed.
                        if client.session_id!=active_owner.worker.ready['session_id']:raise ValueError('stale session')
                        # Like other writes: this page holds the lease, or no page does (then the editor takes it).
                        if controller is not None and controller is not ws:raise ValueError('control lease required')
                        task=asyncio.create_task(page_reload(rid,value['reload'],send,client.session_id))
                        reload_tasks.add(task);task.add_done_callback(reload_tasks.discard)
                        continue
                    elif kind=='project_edit':
                        edit=value['edit']
                        current=await exchange('display')
                        if current['data']['config_sha256']!=edit['base_revision']:raise ValueError('stale configuration')
                        result=await exchange('command',dict(schema='ars.command.v1',request_id=rid,
                            generation=edit['generation'],name='static_position',
                            payload=dict(entity=edit['entity'],position=edit['position'])))
                    else:
                        async with gate:
                            if client.session_id!=active_owner.worker.ready['session_id']:raise ValueError('stale session')
                            if kind=='acquire' and shutting_down:raise ValueError('editor is shutting down')
                            result=await asyncio.to_thread(client.exchange,kind,value.get('command'))
                            if kind=='acquire' and result.get('status')=='ACQUIRED':controller=ws
                            if kind=='release' and controller is ws:controller=None
                    # No queue and no dropped receipts. A slow send closes the connection;
                    # the business request_id remains queryable in CommandService.
                    await send({'type':'result','id':rid,'session_id':client.session_id,'result':result})
                except (ValueError,TypeError,RuntimeError,OSError,TimeoutError) as exc:
                    await send({'type':'result','id':rid,'session_id':client.session_id,'result':{'status':'REJECTED','error':str(exc)}})
                    if client.closed:break  # its worker connection is gone: the page reconnects and acquires again
        except (Exception,asyncio.CancelledError) as exc:
            if not ws.closed:
                with contextlib.suppress(Exception):await send({'type':'error','status':'DISCONNECTED','error':str(exc)})
        finally:
            streaming=False
            for task in (poller,pump):
                if task:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError,asyncio.TimeoutError):await asyncio.wait_for(task,5)
            async with gate:
                if controller is ws:await release_controller()
            if client:await asyncio.to_thread(client.close)
            with contextlib.suppress(Exception):await asyncio.wait_for(ws.close(),5)
            connections.discard(ws);clients.pop(ws,None);pages.pop(ws,None)
        return ws
    async def interrupt_step(request):
        value=await request.json()
        client=clients.get(controller)
        if client is None or value.get('client_id')!=client.client_id or value.get('session_id')!=client.session_id:
            raise web.HTTPForbidden(text='control lease required')
        return web.json_response(await asyncio.to_thread(client.interrupt_step,value.get('request_id'),'pause'))

    async def startup_status(request):
        return web.json_response(startup.snapshot())
    async def startup_action(request):
        try:value=await request.json()
        except ValueError:raise web.HTTPBadRequest(text='startup action body must be JSON') from None
        if not isinstance(value,dict) or set(value)!={'attempt_id'}:
            raise web.HTTPBadRequest(text='startup action body must contain only attempt_id')
        if value['attempt_id']!=startup.attempt_id:
            raise web.HTTPConflict(text='stale startup attempt')
        action=request.match_info['action']
        if action=='cancel':
            if startup.status not in {'CANCELLED','FAILED','READY'}:
                startup.cancel_event.set();startup.update(status='CANCELLING')
            elif startup.status=='READY':raise web.HTTPConflict(text='startup already ready')
        elif action=='retry':
            if startup.status not in {'FAILED','CANCELLED'}:raise web.HTTPConflict(text='startup still active')
            startup.begin()
        else:raise web.HTTPNotFound()
        return web.json_response(startup.snapshot())
    def active_manifest(request):
        if startup.status!='READY' or startup.manifest is None or request.match_info['manifest']!=startup.manifest['manifest_id']:
            raise web.HTTPConflict(text='stale or unavailable manifest')
        return startup.manifest
    async def manifest_page(request):
        root=active_manifest(request)
        try:index=int(request.match_info['page'])
        except ValueError:raise web.HTTPBadRequest(text='invalid page')
        if index<0 or index>=len(root['pages']):raise web.HTTPNotFound()
        from ars.app.runtime.session.visual_resources import page_filename
        path=Path(startup.owner.access).resolve().parent/page_filename(root['manifest_id'],root['header'],index)
        if path.resolve().parent!=Path(startup.owner.access).resolve().parent:raise web.HTTPForbidden()
        raw=await asyncio.to_thread(path.read_bytes)
        info=root['pages'][index]
        if len(raw)!=info['bytes'] or hashlib.sha256(raw).hexdigest()!=info['sha256']:
            raise web.HTTPConflict(text='MANIFEST_PAGE_CORRUPT')
        return web.Response(body=raw,content_type='application/json')
    async def resource(request):
        root=active_manifest(request)
        key=request.match_info['resource'];meta=startup.resources.get(key)
        if meta is None:raise web.HTTPNotFound(text='resource not in active manifest')
        try:offset=int(request.query.get('offset','0'))
        except ValueError:raise web.HTTPBadRequest(text='invalid offset')
        if set(request.query)-{'offset'} or offset<0 or offset>meta['bytes']:raise web.HTTPBadRequest(text='invalid range')
        from ars.app.runtime.session.visual_resources import resource_path
        try:path=resource_path(startup.context.cache,key)
        except ValueError:raise web.HTTPForbidden(text='RESOURCE_PATH_ESCAPE')
        count=min(root['budgets']['resource_chunk_bytes'],meta['bytes']-offset)
        def read():
            if path.stat().st_size!=meta['bytes']:raise ValueError('RESOURCE_TRUNCATED')
            with path.open('rb') as stream:
                stream.seek(offset);raw=stream.read(count)
            if len(raw)!=count:raise ValueError('RESOURCE_TRUNCATED')
            return raw
        async with resource_gate:
            try:raw=await asyncio.to_thread(read)
            except (ValueError,OSError):raise web.HTTPConflict(text='RESOURCE_READ_FAILED')
        return web.Response(body=raw,content_type='application/octet-stream',headers={'ETag':'"'+meta['sha256']+'"','X-ARS-Offset':str(offset),'X-ARS-Resource-Bytes':str(meta['bytes']),'Cache-Control':'private, max-age=3600, immutable'})
    async def broadcast(event):
        async def one(send):
            with contextlib.suppress(Exception):await send(event)
        await asyncio.gather(*(one(send) for send in list(pages.values())))
    def switched():
        nonlocal controller
        controller=None  # no server-side hand-over: pages re-acquire on the new worker (decision 6(b)); a regrant page re-acquires itself
    async def drop(session_id):
        stale=[ws for ws,c in list(clients.items()) if c.session_id==session_id]
        for ws in stale:
            with contextlib.suppress(Exception):await asyncio.wait_for(ws.close(code=1012,message=b'scene reloaded'),5)
        return len(stale)
    from ars.app.runtime.reload.scene_reload import SceneReloader
    reloader=SceneReloader(startup,gate=gate,holder=lambda:clients.get(controller),broadcast=broadcast,switched=switched,drop=drop,
                           regrant_origins=LEASE_REGRANT_ORIGINS)
    # In-process handle for editor-side tools (agent terminal); an AttachedStartup (no scene file) gets none.
    if hasattr(startup,'config'):startup.reloader=reloader
    async def page_reload(rid,value,send,session_id):
        try:result=await reloader.reload(rid,value,origin='page')
        except ValueError as exc:result={'status':'REJECTED','error':str(exc)}
        with contextlib.suppress(Exception):await send({'type':'result','id':rid,'session_id':session_id,'result':result})
    async def scene_reload(request):
        # Loopback tools (agent panel, scene_recon view refresh) reload without a page; the hand-off uses the
        # lease holder's connection when a page holds it, as agent_control does.
        if request.can_read_body:
            try:value=await request.json()
            except ValueError:raise web.HTTPBadRequest(text='scene reload body must be JSON') from None
        else:value={}
        try:result=await reloader.reload('reload-'+uuid.uuid4().hex[:24],value,origin='http')
        except ValueError as exc:raise web.HTTPBadRequest(text=str(exc)) from None
        return web.json_response(result)
    app=web.Application(middlewares=[local_only],client_max_size=MAX_MESSAGE)
    # Optional agent CLI panel (ARS_AGENT_TERMINAL, default off): /agent/* before the static catch-all; off registers nothing.
    async def recover_lease():
        """A lease holder whose worker connection closed (WorkerClient.closed) can never write again, and the worker has
        dropped its lease: close that page so it reconnects and acquires, waiting up to LEASE_RECOVER_S for a holder."""
        ws=controller;client=clients.get(ws)
        if client is None or not client.closed:return
        with contextlib.suppress(Exception):await asyncio.wait_for(ws.close(code=1011,message=b'worker connection lost'),5)
        deadline=time.monotonic()+LEASE_RECOVER_S
        while controller in (None,ws) and time.monotonic()<deadline:await asyncio.sleep(.05)
    async def agent_control(command,*,interrupt=None,journal=False):
        await recover_lease()
        if interrupt is not None:
            client=clients.get(controller)
            if client is None:return None
            return await asyncio.to_thread(client.interrupt_step,interrupt,'agent interrupt')
        if command is None:return None if clients.get(controller) is None else {}
        if command['name']=='pause':
            client=clients.get(controller)
            if client is not None and client._active_step is not None:
                signal=await asyncio.to_thread(client.interrupt_step,client._active_step,'pause')
                if signal['status']=='ACCEPTED' and not journal:return dict(status='APPLIED',request_id=command['request_id'],data=signal)
        # ARS agent tools write through the page holding the control lease, under the same gate as page commands;
        # None means no page holds it (command None only asks that).
        async with gate:
            client=clients.get(controller)
            if client is None or command is None:return None if client is None else {}
            if client.session_id!=startup.owner.worker.ready['session_id']:raise ValueError('stale session')
            result=await asyncio.to_thread(client.exchange,'command',command)
            from ars.front.agent_terminal.session.session_log import worker_result
            worker_result(result,client.session_id,write=True)
            return result
    from ars.front.agent_terminal import attach as attach_agent_terminal
    agents=attach_agent_terminal(app,os.environ,startup=startup,control=agent_control)
    async def episode_pause(sample):
        generation=sample['generation'] if sample is not None else 0
        command=dict(schema='ars.command.v1',request_id='episode-pause-'+uuid.uuid4().hex,
                     generation=generation,name='pause',payload={})
        result=await agent_control(command,journal=True)  # its receipt is the replay boundary
        if result is None:
            client=startup.owner.worker.client
            if client._active_step is not None:
                await asyncio.to_thread(client.interrupt_step,client._active_step,'pause')
            async with gate:
                acquired=await asyncio.to_thread(client.exchange,'acquire')
                if acquired['status']!='ACQUIRED':raise RuntimeError(str(acquired))
                try:result=await asyncio.to_thread(client.exchange,'command',command)
                finally:await asyncio.to_thread(client.exchange,'release')
        if result.get('fault'):return result['fault']
        if result['status']!='APPLIED':raise RuntimeError(str(result))
    async def episode_restore(path):
        # A segment trial resuming from a boundary checkpoint: restored on the lease holder's connection, which then
        # acquires the lease again (the restore drops it), so the agent's tools keep writing through it.
        from ars.app.runtime.session.segments import restore_segment
        await recover_lease()
        async with gate:
            client=clients.get(controller)
            if client is None:raise ConnectionError('checkpoint restore has no control lease')
            try:return await asyncio.to_thread(restore_segment,client,path)
            except Exception as exc:
                if client.closed:raise ConnectionError(f'checkpoint restore: {type(exc).__name__}: {exc}') from exc
                raise
    from ars.front.editor.episode import Episode
    startup.episode=Episode(startup,pause=episode_pause,broadcast=broadcast,agents=agents,restore=episode_restore)
    async def episode_start(request):
        try:
            value=await request.json()
            if not isinstance(value,dict) or set(value)!={'task'}:raise ValueError('expected {task}')
            result=await startup.episode.start(value['task'])
        except (ValueError,KeyError,TypeError) as exc:raise web.HTTPBadRequest(text=str(exc)) from None
        return web.json_response(result)
    app.router.add_post('/episode/start',episode_start)
    app.router.add_get('/ws',websocket)
    app.router.add_post('/step/interrupt',interrupt_step)
    app.router.add_get('/startup',startup_status)
    app.router.add_post('/startup/{action}',startup_action)
    app.router.add_post('/scene/reload',scene_reload)
    app.router.add_get('/manifest/{manifest}/pages/{page}',manifest_page)
    app.router.add_get('/manifest/{manifest}/resources/{resource}',resource)
    app.router.add_get('/{path:.*}',static)
    async def shutdown(app):
        nonlocal shutting_down
        try:
            await startup.episode.close()
            async with gate:
                shutting_down=True
                await release_controller()
            await asyncio.gather(*(ws.close(code=1001,message=b'server shutdown') for ws in list(connections)))
            await reloader.close()
        except BaseException:
            await startup.close()  # aiohttp skips on_cleanup when on_shutdown raises; the worker must still stop
            raise
    async def cleanup(app):
        await startup.close()
    app.on_shutdown.append(shutdown)
    app.on_cleanup.append(cleanup)
    return app


class EditorStartup:
    """HTTP-facing startup state; worker construction and cleanup remain WorkerProcess-owned."""
    def __init__(self,config,context,interpreter,device,port,*,use_cuda_graph=True,checkpoints=False,allow_ik_objectives=False):
        self.config=config;self.context=context;self.interpreter=interpreter;self.device=device
        catalogue=os.environ.get("ARS_CATALOGUE_ROOT")
        self.catalogue=Path(catalogue) if catalogue else None
        self.port=port;self.use_cuda_graph=use_cuda_graph;self.allow_ik_objectives=allow_ik_objectives
        from ars.base.contracts.checkpoint import CheckpointMode
        self.checkpoint_mode=CheckpointMode.parse(checkpoints)
        self.owner=None;self.task=None;self.index=-1
        self.lock=threading.Lock();self.manifest=None;self.resources={}
        self.attempt_id=None;self.status='PREPARING';self.sequence=0;self.stage='http_starting'
        self.started=time.monotonic();self.error=None;self.cancel_event=threading.Event()
        self.prewarm=None  # NeighbourPrewarm when ARS_PREWARM_NEIGHBOURS=1 (serve); requested after every READY revision
        self.spares=None  # process.SparePool when ARS_SPARE_WORKER is on (serve): the reloads' next worker, started after READY
    def update(self,**values):
        with self.lock:
            for key,value in values.items():setattr(self,key,value)
            self.sequence+=1;self.last_progress=time.monotonic()
    def snapshot(self):
        with self.lock:
            return dict(schema='ars.editor-startup.v1',attempt_id=self.attempt_id,status=self.status,
                sequence=self.sequence,stage=self.stage,elapsed_s=time.monotonic()-self.started,
                no_progress_s=time.monotonic()-getattr(self,'last_progress',self.started),
                completed=getattr(self,'completed',None),total=getattr(self,'total',None),
                error=self.error,session_id=self.owner.worker.ready['session_id'] if self.owner else None)
    def begin(self):
        self.index+=1;self.attempt_id=uuid.uuid4().hex;self.started=time.monotonic()
        self.cancel_event=threading.Event();self.error=None;self.sequence=0
        self.update(status='LOADING',stage='config_loading',completed=None,total=None)
        self.task=asyncio.create_task(self.run(self.attempt_id))
    async def run(self,attempt):
        from ars.base.project.revisions import prepare_revision
        from ars.app.runtime.session.process import WorkerProcess
        from ars.app.runtime.reload.replacement import EditorRevision
        from ars.app.runtime.session.visual_resources import load_publication
        worker=None
        try:
            revision=await asyncio.to_thread(prepare_revision,self.config,self.context,self.index)
            self.update(stage='worker_starting')
            def progress(event):
                if attempt!=self.attempt_id or self.cancel_event.is_set():return
                self.update(stage=event['stage'],completed=event.get('completed'),total=event.get('total'))
            from ars.app.runtime.session.segments import worker_checkpoints
            checkpoints=await asyncio.to_thread(worker_checkpoints,self.checkpoint_mode,revision['definition'],self.device,self.use_cuda_graph)
            worker=await asyncio.to_thread(WorkerProcess,self.interpreter,revision,self.context,
                device=self.device,index=self.index,cancel=self.cancel_event,
                progress=progress,use_cuda_graph=self.use_cuda_graph,visual_publication=True,checkpoints=checkpoints,
                allow_ik_objectives=self.allow_ik_objectives)
            if self.cancel_event.is_set():raise RuntimeError('STARTUP_CANCELLED')
            self.update(stage='publication_validation')
            manifest,resources=await asyncio.to_thread(load_publication,worker.ready['access_file'],self.context.cache)
            if self.cancel_event.is_set():raise RuntimeError('STARTUP_CANCELLED')
            await asyncio.to_thread(worker.client.exchange,'release')
            self.owner=EditorRevision(worker,revision,self.context,self.interpreter,self.device)
            self.manifest=manifest;self.resources=resources;worker=None
            self.update(status='READY',stage='scene_published',completed=None,total=None)
            details=dict(schema='ars.editor-ready.v1',url=self.url(),session_id=self.owner.worker.ready['session_id'],
                access_file=self.owner.access,artifact_path=str(self.context.path),attempt_id=attempt,
                manifest_id=manifest['manifest_id'],imports=[n for n in ('newton','warp','numpy') if n in sys.modules])
            self.context.write('editor-ready.json' if self.index==0 else f'editor-ready-{self.index:04d}.json',details)
            print(json.dumps(details),flush=True)
            if self.prewarm is not None:
                with contextlib.suppress(OSError):self.prewarm.request(self.index)
            if self.spares is not None:
                with contextlib.suppress(OSError):await asyncio.to_thread(self.spares.start)
        except Exception as exc:
            if worker:await asyncio.to_thread(worker.close)
            cancelled=self.cancel_event.is_set() and str(exc)!='STARTUP_CLEANUP_FAILED'
            self.context.write(f'startup-failure-{self.index:04d}.json',dict(attempt_id=attempt,error_type=type(exc).__name__,error=str(exc),elapsed_s=time.monotonic()-self.started))
            self.update(status='CANCELLED' if cancelled else 'FAILED',stage='cancelled' if cancelled else self.stage,
                        error=None if cancelled else dict(code=type(exc).__name__,message=str(exc).split('; see ')[0],diagnostic=f'startup-failure-{self.index:04d}.json'))
    def url(self):
        return f'http://127.0.0.1:{self.port}/'
    async def close(self):
        self.cancel_event.set()
        if self.task:await self.task
        if self.spares is not None:await asyncio.to_thread(self.spares.close)
        if self.owner:
            result=await asyncio.to_thread(self.owner.close)
            self.context.write('editor-close.json',result)


class AttachedStartup:
    """A startup that is READY at once, for tests and validators that start and own their worker.

    The worker must publish visuals (`WorkerProcess(..., visual_publication=True)`) because every page's hello
    carries the manifest; `close()` leaves the worker running. Retry/cancel are never accepted (READY)."""
    def __init__(self,access,session_id,*,context=None,publication=False):
        from types import SimpleNamespace
        self.context=context;self.attempt_id=uuid.uuid4().hex;self.status='READY';self.started=time.monotonic()
        self.owner=SimpleNamespace(access=access,worker=SimpleNamespace(ready={'session_id':session_id}))
        self.manifest=None;self.resources={}
        if publication:
            from ars.app.runtime.session.visual_resources import load_publication
            self.manifest,self.resources=load_publication(access,context.cache)
    @classmethod
    def of(cls,worker,context):
        return cls(worker.ready['access_file'],worker.ready['session_id'],context=context,publication=True)
    def snapshot(self):
        return dict(schema='ars.editor-startup.v1',attempt_id=self.attempt_id,status='READY',sequence=1,stage='scene_published',
            elapsed_s=time.monotonic()-self.started,no_progress_s=0.,completed=None,total=None,error=None,
            session_id=self.owner.worker.ready['session_id'])
    def begin(self):raise RuntimeError('an attached startup cannot be retried')
    async def close(self):pass


def serve(config,context,*,worker_python,device,port=8090,editor_root=None,use_cuda_graph=True,checkpoints=False,allow_ik_objectives=False):
    from aiohttp import web
    if not 1024<=port<=65535:raise ValueError('port must be in [1024,65535]')
    root=Path(editor_root) if editor_root else Path(__file__).resolve().parent/'web'
    for name in ('index.html','app.js','style.css','vendor/three.module.js','vendor/three.core.js','vendor/OrbitControls.js','vendor/TransformControls.js'):
        if not (root/name).is_file():raise ValueError('editor assets missing: '+name)
    startup=EditorStartup(config,context,worker_python,device,port,use_cuda_graph=use_cuda_graph,checkpoints=checkpoints,allow_ik_objectives=allow_ik_objectives)
    # Neighbour kernel prewarm after each READY revision (cache and prewarm switches; Start-Editor build-mode default).
    from ars.app.runtime.prewarm import NeighbourPrewarm,neighbours_enabled
    if neighbours_enabled(os.environ):startup.prewarm=NeighbourPrewarm(worker_python,config,device,context.path)
    # One pre-started spare worker for scene reloads (process.SparePool; cache and prewarm switches).
    from ars.app.runtime.session.process import SparePool,spare_enabled
    if spare_enabled(os.environ):startup.spares=SparePool(worker_python,context,device=device)
    app=create_app(root,startup)
    def ready(message):
        details=dict(schema='ars.editor-http-ready.v1',url=startup.url(),artifact_path=str(context.path),imports=[n for n in ('newton','warp','numpy') if n in sys.modules])
        context.write('editor-http-ready.json',details)
        print(json.dumps(details),flush=True)
        startup.begin()
    web.run_app(app,host='127.0.0.1',port=port,print=ready,access_log=None,shutdown_timeout=5)
