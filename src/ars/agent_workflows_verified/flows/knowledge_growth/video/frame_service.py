"""Share one SSH frame worker between the pipeline and its local stdio MCP children."""
import base64
from concurrent.futures import Future
from contextlib import ExitStack, suppress
import json
from multiprocessing.connection import Client, Listener
import os
import shlex
import threading
import time

from ars.agent_workflows_verified.flows.knowledge_growth.video import transport


class TransferInterrupted(ConnectionError):
    def __init__(self, attempts):
        super().__init__('frame worker disconnected during image transfer')
        self.attempts = attempts


def request(endpoint, payload):
    with Client(('127.0.0.1', endpoint['port']), authkey=bytes.fromhex(endpoint['key'])) as conn:
        conn.send_bytes(json.dumps(payload).encode())
        result = json.loads(conn.recv_bytes())
    if 'error' in result:
        if result.get('incomplete_transfers'):
            raise TransferInterrupted(result['incomplete_transfers'])
        raise ValueError(result['error'])
    return result


class _Worker:
    def __init__(self, proc):
        self.proc = proc
        self.pending = {}
        self.lock = threading.Lock()
        self.seq = 0
        self.connected = True
        self.reader = threading.Thread(target=self._receive, daemon=True)
        self.reader.start()

    def _receive(self):
        try:
            for header in self.proc.stdout:
                if not header.endswith(b'\n'):
                    break
                seq, result = json.loads(header)
                sheets = [sheet for span in result.get('spans', []) for sheet in span['sheets']]
                expected = sum(s['nbytes'] for s in sheets)
                started = time.monotonic()
                body = self.proc.stdout.read(expected)
                result['transfer_s'] = time.monotonic() - started
                if len(body) != expected:
                    attempt = dict(sheet_bytes=expected, received_bytes=len(body), transfer_s=result['transfer_s'],
                                   render_s=sum(span['render_s'] for span in result['spans']))
                    with self.lock:
                        self.pending.pop(seq).set_exception(TransferInterrupted([attempt]))
                    break
                offset = 0
                for sheet in sheets:
                    end = offset + sheet['nbytes']
                    sheet['b64'] = base64.b64encode(memoryview(body)[offset:end]).decode()
                    offset = end
                with self.lock:
                    self.pending.pop(seq).set_result(result)
        finally:
            with self.lock:
                self.connected = False
                for future in self.pending.values():
                    future.set_exception(ConnectionError('frame worker disconnected'))
                self.pending.clear()

    def call(self, payload):
        future = Future()
        with self.lock:
            if not self.connected:
                raise ConnectionError('frame worker disconnected')
            self.seq += 1
            self.pending[self.seq] = future
            self.proc.stdin.write((json.dumps([self.seq, payload]) + '\n').encode())
            self.proc.stdin.flush()
        result = future.result()
        if 'error' in result:
            raise ValueError(result['error'])
        return result

    def close(self):
        with suppress(OSError):  # A dropped pipe may fail its final flush on Windows.
            self.proc.stdin.close()
        self.proc.wait()
        self.reader.join()
        self.proc.stdout.close()


class FrameService:
    def __init__(self, host, slots, event):
        self.host, self.event = host, event
        self.connect_lock = threading.Lock()
        self.cmd = shlex.join(['env', 'PYTHONPATH=' + host['src'], host['python'], '-B', '-m',
                               'ars.agent_workflows_verified.flows.knowledge_growth.video.frames', '--serve'])
        with ExitStack() as startup:
            startup.enter_context(slots)
            self.worker = self._connect()
            startup.callback(lambda: self.worker.close())
            key = os.urandom(32)
            self.listener = Listener(('127.0.0.1', 0), authkey=key, backlog=32)
            startup.callback(self.listener.close)
            self.endpoint = dict(port=self.listener.address[1], key=key.hex())
            self.resources = startup.pop_all()
        self.acceptor = threading.Thread(target=self._accept, daemon=True)
        self.acceptor.start()

    def _connect(self):
        return _Worker(transport.open_worker(self.host['ssh'], self.cmd, self.event))

    def call(self, payload):
        if 'source' in payload:
            payload = dict(payload, source={k: v for k, v in payload['source'].items() if k != 'annotation'})
        worker = self.worker
        try:
            return worker.call(payload)
        except OSError as first:
            attempts = getattr(first, 'attempts', [])
            try:
                with self.connect_lock:
                    if self.worker is worker:
                        self.event(step='frame-worker-reconnect', host=self.host['ssh'])
                        worker.close()
                        self.worker = self._connect()
                reply = self.worker.call(payload)
            except OSError as second:
                attempts = attempts + getattr(second, 'attempts', [])
                if attempts:
                    raise TransferInterrupted(attempts) from second
                raise
            if attempts:
                reply['incomplete_transfers'] = attempts
            return reply

    def _accept(self):
        while True:
            conn = self.listener.accept()
            data = conn.recv_bytes()
            if not data:
                conn.close()
                return
            threading.Thread(target=self._reply, args=(conn, data), daemon=True).start()

    def _reply(self, conn, data):
        with conn:
            try:
                result = self.call(json.loads(data))
            except (ValueError, OSError) as exc:
                result = dict(error=str(exc), incomplete_transfers=getattr(exc, 'attempts', []))
            conn.send_bytes(json.dumps(result).encode())

    def close(self):
        with Client(self.listener.address, authkey=bytes.fromhex(self.endpoint['key'])) as conn:
            conn.send_bytes(b'')
        self.acceptor.join()
        self.resources.close()
