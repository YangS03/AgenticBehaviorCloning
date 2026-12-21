"""Strict bounded JSON-line framing with distinct diagnostic failure codes."""
import json

MAX_LINE = 8 * 1024 * 1024


class WireError(ValueError):
    def __init__(self, code, *, received_bytes=0, encoded_bytes=None):
        self.code = code
        self.received_bytes = received_bytes
        self.encoded_bytes = encoded_bytes
        super().__init__(f'{code}: received_bytes={received_bytes}, encoded_bytes={encoded_bytes}, limit={MAX_LINE}')


class RawJSON:
    """A value already encoded by `encode_value`, spliced into `encode` output as is.

    One published state is encoded once and every reply that carries it shares the bytes; the line is byte-identical
    to encoding the decoded value in place, because compact JSON of a nested value does not depend on its context."""
    __slots__ = ('data',)

    def __init__(self, data):
        if not isinstance(data, bytes):
            raise TypeError('RawJSON holds bytes from encode_value')
        self.data = data


# Stands in for a RawJSON while the envelope is encoded. A JSON string with NUL characters never occurs in the
# envelopes that carry one (schema, session/request ids, status and sequence fields are validated identifiers).
_RAW_TOKEN = '\x00ars-raw\x00'
_RAW_ENCODED = json.dumps(_RAW_TOKEN).encode('ascii')


def encode_value(value):
    """Compact JSON bytes of one value, exactly as `encode` writes it inside a line (no newline, no size limit)."""
    try:
        return json.dumps(value, allow_nan=False, separators=(',', ':')).encode('utf-8')
    except (ValueError, TypeError, UnicodeError) as exc:
        raise WireError('WIRE_SERIALIZATION_FAILED') from exc


def encode(value):
    raw = []

    def splice(item):
        if isinstance(item, RawJSON):
            raw.append(item.data)
            return _RAW_TOKEN
        raise TypeError(f'Object of type {type(item).__name__} is not JSON serializable')
    try:
        result = (json.dumps(value, allow_nan=False, separators=(',', ':'), default=splice) + '\n').encode('utf-8')
    except (ValueError, TypeError, UnicodeError) as exc:
        raise WireError('WIRE_SERIALIZATION_FAILED') from exc
    if raw:
        parts = result.split(_RAW_ENCODED)
        if len(parts) != len(raw) + 1:
            raise WireError('WIRE_SERIALIZATION_FAILED')
        result = b''.join(p for pair in zip(parts, raw + [b'']) for p in pair)
    if len(result) > MAX_LINE:
        raise WireError('WIRE_LIMIT_EXCEEDED', encoded_bytes=len(result))
    return result


def decode(line):
    if not line:
        raise WireError('WIRE_EOF')
    if len(line) > MAX_LINE:
        raise WireError('WIRE_LIMIT_EXCEEDED', received_bytes=len(line))
    if not line.endswith(b'\n'):
        raise WireError('WIRE_TRUNCATED', received_bytes=len(line))
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise WireError('WIRE_DUPLICATE_FIELD', received_bytes=len(line))
            result[key] = value
        return result
    def constant(value):
        raise WireError('WIRE_NONFINITE', received_bytes=len(line))
    try:
        value = json.loads(line, object_pairs_hook=pairs, parse_constant=constant)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise WireError('WIRE_INVALID_JSON', received_bytes=len(line)) from exc
    if not isinstance(value, dict):
        raise WireError('WIRE_NOT_OBJECT', received_bytes=len(line))
    return value
