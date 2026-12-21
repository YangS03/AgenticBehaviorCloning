"""The analysis agent's tools: a stdio MCP server (one JSON-RPC message per line) for `codex exec`.

frames(clip, t0, t1, interval, width): whole-frame contact sheets of one clip, extracted on the frame host
  (frames.py over ssh); returned as images. Only the tile width and the sampling interval vary.
annotation(clip): the clip's dataset annotation (secondary context), as text.
Every call is one line of the log (frames, sheet sizes, estimated image tokens, seconds).

usage: python -m ars.agent_workflows_verified.flows.knowledge_growth.video.tools --clips clips.json --config config.json --log L
       [--save DIR]"""
import argparse
import json
import math
import shlex
import subprocess
import sys
import time
from pathlib import Path

from ars.agent_workflows_verified.flows.knowledge_growth.video import frame_service, transport

PROTOCOLS = ('2025-06-18', '2025-03-26', '2024-11-05')


def image_tokens(w, h):
    """Estimated input tokens of one image (32 px patches, multiplier 1.2)."""
    return round(math.ceil(w / 32) * math.ceil(h / 32) * 1.2)


def _obj(props, required):
    return {'type': 'object', 'properties': props, 'required': list(required), 'additionalProperties': False}


def frame_metrics(spans, transfer_s):
    sheets = [sheet for span in spans for sheet in span['sheets']]
    size = sum(s['nbytes'] if 'nbytes' in s else len(s['b64']) // 4 * 3 - s['b64'][-2:].count('=') for s in sheets)
    return dict(sheet_bytes=size, transfer_s=round(transfer_s, 4) if transfer_s is not None else None,
                render_s=round(sum(s['render_s'] for s in spans), 4) if all('render_s' in s for s in spans) else None,
                image_tokens=sum(image_tokens(s['w'], s['h']) for s in sheets))


class Server:
    def __init__(self, clips, config, log, save=None):
        self.clips = json.loads(Path(clips).read_text(encoding='utf-8'))
        self.cfg = json.loads(Path(config).read_text(encoding='utf-8'))
        self.log, self.save = Path(log), (Path(save) if save else None)
        self.ncall = 0
        f = self.cfg['frames']
        self.widths, self.min_interval, self.max_frames = f['widths'], f['min_interval_s'], f['max_frames_per_call']
        span = {'t0': {'type': 'number'}, 't1': {'type': 'number'},
                'interval': {'type': 'number', 'minimum': self.min_interval},
                'width': {'type': 'integer', 'enum': self.widths}}
        self.tools = {
            'frames': ('Whole-frame contact sheets, with clip-time labels. Supply spans for a batch or '
                       't0, t1, interval and width for one span. Up to %d frames per span.' % self.max_frames,
                       _obj({'clip': {'type': 'string'}, **span,
                             'spans': {'type': 'array', 'minItems': 1, 'items': _obj(span, span)}}, ('clip',))),
            'annotation': ('The dataset annotation of a clip (captions, narration, machine labels), in clip time. '
                           'Secondary context, often poor: read it after you have looked at the frames.',
                           _obj({'clip': {'type': 'string'}}, ('clip',))),
        }

    def _log(self, entry):
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(entry, ts=round(time.time(), 1)), ensure_ascii=False) + '\n')

    def frames(self, a):
        c = self.clips.get(a.get('clip'))
        if not c:
            raise ValueError(f"unknown clip {a.get('clip')!r}; clips: {sorted(self.clips)}")
        spans = a.get('spans', [a])
        self.ncall += 1
        specs = [self._span(c, span, f'f{self.ncall:03d}_{i:02d}') for i, span in enumerate(spans)]
        t = time.monotonic()
        incomplete = []
        if 'endpoint' in self.cfg:
            reply = frame_service.request(self.cfg['endpoint'], dict(op='render', clip=a['clip'], source=c, spans=specs))
            results, transfer_s = reply['spans'], reply['transfer_s']
            incomplete = reply.get('incomplete_transfers', [])
            basis = 'response_body'
        else:
            results = [self._legacy(c, **spec) for spec in specs]
            elapsed = time.monotonic() - t
            transfer_s = elapsed - sum(r['render_s'] for r in results) if all('render_s' in r for r in results) else None
            basis = 'local' if self.cfg['frame_host'] == 'local' else 'ssh_elapsed_minus_render'
            if basis == 'local':
                transfer_s = None
        content = []
        for res, spec in zip(results, specs):
            content.extend(self._content(a['clip'], res, spec))
        self._log(dict(tool='frames', clip=a['clip'], frames=sum(len(r['frames']) for r in results), spans=specs, transfer_basis=basis,
                       s=round(time.monotonic() - t, 3), incomplete_transfers=incomplete, **frame_metrics(results, transfer_s)))
        return content

    def _span(self, c, a, prefix):
        width = int(a['width'])
        if width not in self.widths:
            raise ValueError(f'width must be one of {self.widths}')
        interval = max(float(a['interval']), self.min_interval)
        t0, t1 = sorted((float(a['t0']), float(a['t1'])))
        t0, t1 = max(0.0, t0), min(float(c['duration_s']), t1)
        if t0 > t1:
            raise ValueError('frame interval falls outside the clip')
        return dict(origin=c['origin'], t0=t0, t1=t1, interval=interval, width=width,
                    max_frames=self.max_frames, prefix=prefix)

    def _legacy(self, c, origin, t0, t1, interval, width, max_frames, prefix):
        h = self.cfg['frame_host']
        if h == 'local':
            from ars.agent_workflows_verified.flows.knowledge_growth.video import frames
            return frames.run(c['video'], origin, t0, t1, interval, width, c.get('rotate', 0), max_frames, prefix)
        cmd = (f"cd /tmp && PYTHONPATH={h['src']} {h['python']} -m ars.agent_workflows_verified.flows.knowledge_growth.video.frames "
               f"--video {shlex.quote(c['video'])} --origin {origin} --t0 {t0} --t1 {t1} --interval {interval} "
               f"--width {width} --rotate {int(c.get('rotate', 0))} --max-frames {max_frames} --prefix {prefix}")
        r = transport.ssh(h['ssh'], cmd, lambda **e: self._log(e), timeout=600)
        if r.returncode:
            raise ValueError('frame extraction failed: ' + r.stderr.decode('utf-8', 'replace')[-800:])
        return json.loads(r.stdout.decode('utf-8'))

    def _content(self, clip, res, spec):
        t0, t1, width, interval = (spec[k] for k in ('t0', 't1', 'width', 'interval'))
        content, toks = [], 0
        for s in res['sheets']:
            toks += image_tokens(s['w'], s['h'])
            content.append({'type': 'image', 'data': s['b64'], 'mimeType': 'image/jpeg'})
            if self.save:
                import base64
                self.save.mkdir(parents=True, exist_ok=True)
                (self.save / f"{clip}__{s['name']}").write_bytes(base64.b64decode(s['b64']))
        fr = res['frames']
        head = (f"{len(fr)} frames of clip {clip} from {fr[0] if fr else t0}s to {fr[-1] if fr else t1}s, every "
                f"{(fr[1] - fr[0]) if len(fr) > 1 else interval:.3f}s, tile width {width}px, {len(res['sheets'])} sheet(s), "
                f"about {toks} image tokens.")
        return [{'type': 'text', 'text': head}] + content

    def annotation(self, a):
        c = self.clips.get(a.get('clip'))
        if not c:
            raise ValueError(f"unknown clip {a.get('clip')!r}")
        text = c.get('annotation') or '(this clip has no annotation)'
        self._log(dict(tool='annotation', clip=a['clip'], chars=len(text)))
        return [{'type': 'text', 'text': text}]

    def call(self, name, a):
        started = time.monotonic()
        try:
            if name not in self.tools:
                raise ValueError(f'unknown tool {name}')
            return getattr(self, name)(a), False
        except (ValueError, KeyError, OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as e:
            metrics = dict(sheet_bytes=None, transfer_s=None, render_s=None, s=round(time.monotonic() - started, 3)) if name == 'frames' else {}
            if isinstance(e, frame_service.TransferInterrupted):
                metrics.update(e.attempts[-1], incomplete_transfers=e.attempts)
            self._log(dict(tool=name, args=a, error=str(e)[:500], **metrics))
            return [{'type': 'text', 'text': f'error: {e}'}], True

    def answer(self, m):
        rid, method, params = m.get('id'), m.get('method'), m.get('params') or {}
        if method is None or 'id' not in m:
            return None
        if method == 'initialize':
            asked = params.get('protocolVersion')
            result = {'protocolVersion': asked if asked in PROTOCOLS else PROTOCOLS[0],
                      'capabilities': {'tools': {'listChanged': False}},
                      'serverInfo': {'name': 'vf', 'title': 'ARS video frame tools', 'version': '0.1.0'}}
        elif method == 'ping':
            result = {}
        elif method == 'tools/list':
            result = {'tools': [{'name': k, 'description': d, 'inputSchema': s} for k, (d, s) in self.tools.items()]}
        elif method == 'tools/call':
            content, err = self.call(params.get('name'), params.get('arguments') or {})
            result = {'content': content, 'isError': err}
        elif method in ('resources/list', 'resources/templates/list', 'prompts/list'):
            result = {'resources/list': {'resources': []}, 'resources/templates/list': {'resourceTemplates': []},
                      'prompts/list': {'prompts': []}}[method]
        else:
            return {'jsonrpc': '2.0', 'id': rid, 'error': {'code': -32601, 'message': f'{method} is not supported'}}
        return {'jsonrpc': '2.0', 'id': rid, 'result': result}

    def serve(self):
        for raw in sys.stdin.buffer:
            if not raw.strip():
                continue
            try:
                m = json.loads(raw)
            except ValueError:
                reply = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'parse error'}}
            else:
                reply = self.answer(m) if isinstance(m, dict) else None
            if reply is not None:
                sys.stdout.buffer.write((json.dumps(reply, ensure_ascii=False) + '\n').encode('utf-8'))
                sys.stdout.buffer.flush()


def main(argv=None):
    p = argparse.ArgumentParser(prog='vf', description=__doc__.splitlines()[0])
    p.add_argument('--clips', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--log', required=True)
    p.add_argument('--save')
    a = p.parse_args(argv)
    Server(a.clips, a.config, a.log, a.save).serve()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
