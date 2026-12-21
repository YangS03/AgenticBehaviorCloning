"""Compatibility import for the shared agent access contract."""
from ars.base.contracts.agent.tags import *  # noqa: F401,F403

import json

def content_tree(blocks):
    """A tool result as one JSON tree: MCP content blocks become `$image` plus the fields of their JSON text blocks."""
    tree = {}
    for block in blocks:
        if block.get('type') == 'image':
            tree[IMAGE] = block.get('mimeType', 'image')
        elif block.get('type') == 'text':
            parsed = json.loads(block['text'])
            tree.update(parsed if isinstance(parsed, dict) else {'text': parsed})
    return tree
