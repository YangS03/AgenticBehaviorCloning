"""Engine-free persistent client. Any failed exchange, a socket timeout included, closes it for good (`closed`):
the caller connects again. Editor page sockets (front/editor/server.PAGE_SOCKET_S) outlast the bus reply window (30 s)."""
from copy import deepcopy
import socket
import threading
import uuid
from ars.base.contracts.validate import read_json
from ars.base.contracts.protocol.wire import encode,decode,MAX_LINE


class WorkerClient:
    def __init__(self,access,*,timeout=30.):
        descriptor=read_json(access) if not isinstance(access,dict) else deepcopy(access)
        if descriptor.get('schema')!='ars.worker-access.v1' or descriptor.get('host')!='127.0.0.1':raise ValueError('unsupported worker descriptor')
        self._descriptor=descriptor
        self._active_step=None
        self.session_id=descriptor['session_id']
        self._lock=threading.Lock();self._socket=None;self._stream=None
        try:
            self._socket=socket.create_connection((descriptor['host'],descriptor['port']),timeout=timeout)
            self._stream=self._socket.makefile('rwb')
            self._stream.write(encode({'schema':'ars.worker-hello.v1','session_id':self.session_id,'token':descriptor['token']}));self._stream.flush()
            ready=decode(self._stream.readline(MAX_LINE+1))
            if ready.get('status')!='CONNECTED':raise ValueError('worker rejected connection: '+str(ready.get('error','unknown')))
            self.client_id=ready['client_id']
        except BaseException:
            self.close();raise

    def interrupt_step(self,request_id,reason):
        with WorkerClient(self._descriptor) as signal:
            return signal.exchange('interrupt',payload=dict(client_id=self.client_id,request_id=request_id,reason=reason))

    def exchange(self,kind,command=None,payload=None,*,timeout=...,request_id=None):
        """timeout: this call's socket timeout (None waits until the worker replies or closes); ... keeps the connection's."""
        active=self._active_step
        if active is not None and (kind=='stop' or kind=='command' and command['name']=='pause'):
            self.interrupt_step(active,'stop' if kind=='stop' else 'pause')
        with self._lock:
            if self._stream is None:raise RuntimeError('worker connection closed; reconnect before retrying')
            message={'schema':'ars.worker-request.v1','session_id':self.session_id,'id':request_id or uuid.uuid4().hex,'kind':kind}
            if command is not None:message['command']=deepcopy(command)
            if payload is not None:message['payload']=deepcopy(payload)
            stepping = kind=='command' and (command['name'] in {'step','robot_motion','base_move','controller_run'} or
                command['name']=='tcp_target' and 'steps' in command['payload'] or 'release_steps' in command['payload'] or 'ramp_steps' in command['payload'])
            if stepping:self._active_step=command['request_id']
            try:
                if timeout is not ...:previous=self._socket.gettimeout();self._socket.settimeout(timeout)
                self._stream.write(encode(message));self._stream.flush()
                response=decode(self._stream.readline(MAX_LINE+1))
                if timeout is not ...:self._socket.settimeout(previous)
                if response.get('id')!=message['id'] or response.get('session_id')!=self.session_id:raise ValueError('worker reply identity mismatch')
                self.last_timing=deepcopy(response.get('timing'))
                return response['result']
            except BaseException:
                self.close();raise
            finally:
                if stepping:self._active_step=None

    @property
    def closed(self):
        return self._stream is None

    def close(self):
        if self._socket is not None:
            try:self._socket.shutdown(socket.SHUT_RDWR)
            except OSError:pass
        if self._stream is not None:self._stream.close();self._stream=None
        if self._socket is not None:self._socket.close();self._socket=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
