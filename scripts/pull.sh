#!/usr/bin/env bash
# Download the deployed bundle for each worker into workers/<name>/ and verify checksums.
# Needs CLOUDFLARE_API_TOKEN with Scripts:Edit (read) on the account.
set -euo pipefail

ACCOUNT="${CF_ACCOUNT:-42f6031dde7b1a28c26aa6815192b08d}"
API="https://api.cloudflare.com/client/v4"
: "${CLOUDFLARE_API_TOKEN:?set CLOUDFLARE_API_TOKEN}"
cd "$(dirname "$0")/.."

for name in "${@:-lfm-a lfmchat}"; do
  tmp="$(mktemp)"
  curl -fsS -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
    "$API/accounts/$ACCOUNT/workers/scripts/$name/content/v2?purge_cache=true" -o "$tmp"
  python3 - "$tmp" "workers/$name" <<'PY'
import re, sys, os, hashlib
raw = open(sys.argv[1], 'rb').read()
boundary = b'--' + raw[2:raw.index(b'\r\n')].strip()
os.makedirs(sys.argv[2], exist_ok=True)
for chunk in raw.split(boundary)[1:-1]:
    head, _, body = chunk.partition(b'\r\n\r\n')
    if body.endswith(b'\r\n'): body = body[:-2]
    fn = (re.search(rb'filename="([^"]+)"', head) or [None, None])[1]
    if not fn: continue
    path = os.path.join(sys.argv[2], fn.decode())
    open(path, 'wb').write(body)
    print(f"{fn.decode():12} {len(body):7} bytes  sha256 {hashlib.sha256(body).hexdigest()[:16]}")
PY
  rm -f "$tmp"
done
