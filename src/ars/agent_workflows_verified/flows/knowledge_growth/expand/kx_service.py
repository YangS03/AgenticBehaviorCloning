"""The kx MCP server as a long-lived service on the tree host, reached through one ssh tunnel instead of one ssh per
session (the ssh connect from the client takes seconds, and tens of seconds when the link is slow).

  serve   on the tree host: listen on 127.0.0.1:PORT; each connection is one session. Its first line is the JSON list
          of the session's kx arguments (what `kx` takes: --root, --index, --log, --session, ...), then the
          connection carries that session's MCP stdio stream. Each connection runs in its own forked process with
          the kx code loaded at start (restart the service after a change to it); writes still take the tree's OS
          lock, so the semantics are those of a kx process per session.
  client  on the driver host: what Codex starts as the session's stdio MCP server. It connects to the forwarded
          port, sends the arguments line and relays stdin and stdout. Standard library only.
  tunnel  on the driver host: keeps `ssh -N -L 127.0.0.1:PORT:127.0.0.1:PORT HOST` up, restarting it when it drops.
          Per-command ssh options only; no ssh configuration is changed.

usage: python -m ars.agent_workflows_verified.flows.knowledge_growth.expand.kx_service serve --port P [--pid-file F]
       python kx_service.py client PORT -- KX_ARGS...
       python kx_service.py tunnel --host H --port P [--ssh ssh]
A driver uses it when its host settings say "kx_route": "tunnel" (with "kx_port"); "ssh" (the default) keeps one ssh
per session. client_argv() builds the client command."""
import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path


def client_argv(kx_args, port, python=None):
    """The stdio MCP server command of one session over the tunnel: this file run as `client`."""
    return [python or sys.executable, '-I', '-B', str(Path(__file__).resolve()), 'client', str(port), '--',
            *[str(a) for a in kx_args]]


def kx_args(argv):
    """The kx arguments of a session.kx_command argv (after the interpreter, boot code and src)."""
    return list(argv[argv.index('--root'):])


def _pump(read, write, done):
    try:
        while True:
            data = read()
            if not data:
                break
            write(data)
    except OSError:
        pass
    finally:
        done.set()


def client(port, args, *, host='127.0.0.1', stdin=None, stdout=None):
    stdin = stdin or sys.stdin.buffer
    stdout = stdout or sys.stdout.buffer
    for k in range(20):  # the tunnel may be reconnecting
        try:
            sock = socket.create_connection((host, port), timeout=10)
            break
        except OSError:
            if k == 19:
                raise
            time.sleep(1)
    sock.settimeout(None)
    sock.sendall((json.dumps(args) + '\n').encode('utf-8'))
    done = threading.Event()

    def out(data):
        stdout.write(data)
        stdout.flush()

    def up():
        line = stdin.readline()
        while line:
            sock.sendall(line)
            line = stdin.readline()
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass

    threading.Thread(target=up, daemon=True).start()
    threading.Thread(target=_pump, args=(lambda: sock.recv(65536), out, done), daemon=True).start()
    done.wait()
    sock.close()
    return 0


def serve(port, *, bind='127.0.0.1', pid_file=None):
    import socketserver
    from ars.agent_workflows_verified.flows.knowledge_growth.expand import kx

    class Session(socketserver.StreamRequestHandler):
        def handle(self):
            args = json.loads(self.rfile.readline())
            print(json.dumps({'t': time.strftime('%Y-%m-%dT%H:%M:%S'), 'pid': os.getpid(),
                              'session': args[args.index('--session') + 1] if '--session' in args else None}),
                  flush=True)
            kx.session_server(args).serve(self.rfile, self.wfile)

    class Server(socketserver.ForkingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        block_on_close = False

    with Server((bind, port), Session) as srv:
        if pid_file:
            Path(pid_file).write_text(f'{os.getpid()}\n', encoding='utf-8')
        print(json.dumps({'listening': f'{bind}:{srv.server_address[1]}', 'port': srv.server_address[1],
                          'pid': os.getpid()}), flush=True)
        srv.serve_forever()


def tunnel(host, port, *, ssh='ssh', wait=5):
    argv = [ssh, '-N', '-T', '-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=15',
            '-o', 'ServerAliveCountMax=3', '-o', 'ConnectTimeout=30', '-L', f'127.0.0.1:{port}:127.0.0.1:{port}', host]
    while True:
        t0 = time.time()
        print(json.dumps({'t': time.strftime('%Y-%m-%dT%H:%M:%S'), 'start': ' '.join(argv)}), flush=True)
        code = subprocess.call(argv)
        print(json.dumps({'t': time.strftime('%Y-%m-%dT%H:%M:%S'), 'exit': code, 'up_s': round(time.time() - t0)}),
              flush=True)
        time.sleep(wait)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ['client']:
        rest = argv[2:]
        return client(int(argv[1]), rest[1:] if rest[:1] == ['--'] else rest)
    p = argparse.ArgumentParser(prog='kx_service', description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('serve')
    s.add_argument('--port', type=int, required=True)
    s.add_argument('--bind', default='127.0.0.1')
    s.add_argument('--pid-file')
    t = sub.add_parser('tunnel')
    t.add_argument('--host', required=True)
    t.add_argument('--port', type=int, required=True)
    t.add_argument('--ssh', default='ssh')
    a = p.parse_args(argv)
    if a.cmd == 'serve':
        serve(a.port, bind=a.bind, pid_file=a.pid_file)
    else:
        tunnel(a.host, a.port, ssh=a.ssh)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
