"""Lossless payload deltas for the session tool and RPC logs."""
import base64
import json
from pathlib import Path
import zlib


def pack(value, *, sort_keys=False):
    return json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, separators=(',', ':')).encode()


def changes(old, new, path, edits):
    if type(old) is type(new):
        if isinstance(new, dict):
            for key in old.keys() - new.keys():
                edits.append(['del', path + [key]])
            for key, item in new.items():
                if key in old:
                    changes(old[key], item, path + [key], edits)
                else:
                    edits.append(['set', path + [key], item])
            return
        if isinstance(new, list) and len(new) == len(old):
            for i, item in enumerate(new):
                changes(old[i], item, path + [i], edits)
            return
        if old == new and (not isinstance(new, float) or repr(old) == repr(new)):
            return
        if isinstance(new, str) and len(new) > 512:
            compressor = zlib.compressobj(1, zdict=old.encode()[-32768:])
            delta = base64.b64encode(compressor.compress(new.encode()) + compressor.flush()).decode()
            if len(delta) < len(new):
                edits.append(['text', path, delta])
                return
    edits.append(['set', path, new])


def payload(row):
    if 'tool' in row:
        return row, row['tool'], ('result', 'receipts')
    msg = row.get('msg')
    if isinstance(msg, dict):
        params = msg.get('params')
        item = params.get('item') if isinstance(params, dict) else None
        if isinstance(item, dict) and item.get('type') == 'mcpToolCall':
            return item, item.get('tool'), ('result',) if item.get('result') is not None or 'payload_delta' in row else ()
    return {}, None, ()


def summarize(value, path, arrays, blob):
    if isinstance(value, list):
        matrix = value if value and isinstance(value[0], list) else [value]
        width = len(matrix[0])
        if width * len(matrix) >= 256 and all(isinstance(r, list) and len(r) == width
                and all(type(x) in (int, float) for x in r) for r in matrix):
            arrays.append(path)
            return dict(shape=[width] if matrix[0] is value else [len(matrix), width],
                        min=min(map(min, matrix)), max=max(map(max, matrix)),
                        blob=blob(pack(value)))
        return [summarize(v, path + [i], arrays, blob) for i, v in enumerate(value)]
    if isinstance(value, dict):
        return {k: summarize(v, path + [k], arrays, blob) for k, v in value.items()}
    return value


class PayloadCodec:
    def __init__(self):
        self.previous = {}

    def encode(self, row):
        body, tool, fields = payload(row)
        if tool and any(k in body for k in fields):
            current = {k: body[k] for k in fields if k in body}
            snapshot = pack(current, sort_keys=True)
            previous = self.previous.get(tool)
            if previous is not None:
                edits = []
                changes(json.loads(previous), current, [], edits)
                reference = {'previous_tool': tool, 'edits': edits}
                edit_bytes = pack(edits)
                if len(edit_bytes) > 1024:
                    # Dense numerical patches repeat paths and indices.
                    compressed = base64.b64encode(zlib.compress(edit_bytes, 1)).decode()
                    reference = {'previous_tool': tool, 'compressed_edits': compressed}
                    if len(compressed) >= len(snapshot) // 2:
                        compressor = zlib.compressobj(1, zdict=previous[-32768:])
                        data = compressor.compress(snapshot) + compressor.flush()
                        delta = base64.b64encode(data).decode()
                        if len(delta) < len(compressed):
                            reference = {'previous_tool': tool, 'compressed_payload': delta}
                if len(pack(reference)) < len(snapshot):
                    row['payload_delta'] = reference
                    for key in current:
                        del body[key]
            self.previous[tool] = snapshot
        return row

    def decode(self, row):
        body, tool, fields = payload(row)
        reference = row.pop('payload_delta', None)
        if reference:
            previous = self.previous[reference['previous_tool']]
            edits = reference.get('edits', ())
            if 'compressed_payload' in reference:
                decoder = zlib.decompressobj(zdict=previous[-32768:])
                current = json.loads(decoder.decompress(base64.b64decode(reference['compressed_payload'])))
            else:
                current = json.loads(previous)
                if 'compressed_edits' in reference:
                    edits = json.loads(zlib.decompress(base64.b64decode(reference['compressed_edits'])))
            for op, path, *values in edits:
                parent = current
                for part in path[:-1]:
                    parent = parent[part]
                key = path[-1]
                if op == 'del':
                    del parent[key]
                elif op == 'text':
                    decoder = zlib.decompressobj(zdict=parent[key].encode()[-32768:])
                    parent[key] = decoder.decompress(base64.b64decode(values[0])).decode()
                else:
                    parent[key] = values[0]
            body.update(current)
        if tool and any(k in body for k in fields):
            self.previous[tool] = pack({k: body[k] for k in fields if k in body}, sort_keys=True)
        return row


NOT_PACKAGED = 'not packaged'  # a recon package leaves the session blobs out unless packed with --session-blobs


def _blob(path, reference):
    """The bytes of blob `reference` beside session log `path`, or None when this copy has no such blob."""
    try:
        return (path.parent.parent / 'blobs' / reference['blob']).read_bytes()
    except FileNotFoundError:
        return None


def records(path, *, metadata_only=False):
    """Decoded rows of a session log. An array or image whose blob is absent keeps its reference, with
    missing=NOT_PACKAGED."""
    path = Path(path)
    codec = PayloadCodec()
    while True:
        with path.open('rb') as stream:
            for line in stream:
                row = json.loads(line)
                if 'rotate_to' in row:
                    path = path.with_name(row['rotate_to'])
                    break
                if not metadata_only:
                    codec.decode(row)
                    body, _, _ = payload(row)
                    for parts in row.pop('array_paths', []):
                        parent = body
                        for part in parts[:-1]:
                            parent = parent[part]
                        key = parts[-1]
                        data = _blob(path, parent[key])
                        parent[key] = {**parent[key], 'missing': NOT_PACKAGED} if data is None else json.loads(data)
                    for parts in row.pop('image_paths', []):
                        parent = row
                        for part in parts:
                            parent = parent[part]
                        data = _blob(path, parent['data'])
                        parent['data'] = ({**parent['data'], 'missing': NOT_PACKAGED} if data is None
                                          else base64.b64encode(data).decode())
                yield row
            else:
                return
