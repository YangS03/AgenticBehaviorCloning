#!/usr/bin/env bash
# Run on the host with SSH access in both transfer directions.
set -eu
local_dir=$1
peer_dir=$2
finished() {
    python3 -I -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["finished"])' "$1"
}
while :; do
    if [[ -f "$local_dir/state.receipts.json" ]] &&
       rsync -tc --timeout=30 "$peer_dir/state.receipts.json" "$local_dir/peer.json"; then
        # Test the local flag before sending, so the final transfer includes it.
        both=false
        if finished "$local_dir/state.receipts.json" && finished "$local_dir/peer.json"; then both=true; fi
        if rsync -tc --timeout=30 "$local_dir/state.receipts.json" "$peer_dir/peer.json" && "$both"; then break; fi
    fi
    sleep 120
done
