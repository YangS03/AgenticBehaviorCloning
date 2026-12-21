"""Retry batch SSH commands and the connection handshake of a stdio MCP server."""
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time


_DROPPED = re.compile(rb'kex_exchange_identification|connection (?:closed|reset|timed out|refused)|broken pipe', re.I)
_WAITS = (40, 80, 160, 320)


def module_command(host, module, args):
    return (f"cd /tmp && PYTHONPATH={shlex.quote(host['src'])} {host['python']} -m "
            f"ars.agent_workflows_verified.flows.knowledge_growth.video.{module} " + shlex.join(map(str, args)))


def _stdio_session(argv):
    # Only hand MCP its stdin after the remote shell acknowledges startup.
    proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    if proc.stdout.readline().rstrip() == b'ready':
        def forward():
            with proc.stdin:
                while block := os.read(sys.stdin.fileno(), 65536):
                    proc.stdin.write(block)
                    proc.stdin.flush()

        threading.Thread(target=forward, daemon=True).start()
        for line in proc.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        return subprocess.CompletedProcess(argv, proc.wait()), True
    proc.stdin.close()
    return subprocess.CompletedProcess(argv, proc.wait(), stderr=b''), False


def open_worker(host, cmd, event):
    argv = ['ssh', '-T', '-C', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host, 'exec ' + cmd]
    for attempt in range(len(_WAITS) + 1):
        proc = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        if proc.stdout.readline().strip() == b'ready':
            return proc
        proc.stdin.close()
        rc = proc.wait()
        if rc != 255 or attempt == len(_WAITS):
            raise OSError(f'frame worker startup failed (rc {rc})')
        wait = _WAITS[attempt]
        event(step='ssh-retry', host=host, attempt=attempt + 1, wait_s=wait, rc=rc)
        time.sleep(wait)


def ssh(host, cmd, event, *, data=None, timeout=None, stdio=False):
    argv = ['ssh', '-T', '-o', 'BatchMode=yes', host]
    waits = (2, 4, 8, 16) if stdio else _WAITS  # MCP has a 120 s startup deadline.
    if stdio:
        argv[1:1] = ['-o', 'ConnectTimeout=10']
        argv.append('echo ready && exec ' + cmd)
    else:
        # A link that dies mid-command leaves ssh waiting for ever (seen: a 1 h hang reading an 8 KB file); keepalives
        # end it with 255 within about a minute, which is retried below like any dropped connection.
        argv[1:1] = ['-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=4']
        # OpenSSH also returns 255 when the remote command itself exits 255.
        argv.append(f'( {cmd} ) || {{ rc=$?; echo ars-remote-exit >&2; exit "$rc"; }}')
    for attempt in range(len(waits) + 1):
        if stdio:
            r, connected = _stdio_session(argv)
            if connected:
                return r
        else:
            try:
                r = subprocess.run(argv, input=data, capture_output=True, timeout=timeout)
            except subprocess.TimeoutExpired:  # the remote command outran `timeout`: a failure the caller sees, no rerun
                return subprocess.CompletedProcess(argv, 255, stdout=b'',
                                                   stderr=f'ssh: command timed out after {timeout} s'.encode())
            if r.stderr.endswith(b'ars-remote-exit\n'):
                r.stderr = r.stderr.removesuffix(b'ars-remote-exit\n')
                return r
        if (not r.returncode or attempt == len(waits) or
                (r.returncode != 255 and not _DROPPED.search(r.stderr))):
            return r
        wait = waits[attempt]
        event(step='ssh-retry', host=host, attempt=attempt + 1, wait_s=wait,
              error=r.stderr.decode('utf-8', 'replace')[-300:], rc=r.returncode)
        time.sleep(wait)


if __name__ == '__main__':
    def log(**entry):
        print(json.dumps(entry), file=sys.stderr, flush=True)

    sys.exit(ssh(sys.argv[1], shlex.join(sys.argv[2:]), log, stdio=True).returncode)
