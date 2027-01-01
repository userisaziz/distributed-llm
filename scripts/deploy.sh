#!/usr/bin/env bash
# Re-deploy a worker from its local copy, reasserting the bindings in settings.json.
# Bindings survive a plain content PUT, so this is also the way to change ROLE or a namespace id.
# Needs CLOUDFLARE_API_TOKEN with Scripts:Edit.
set -euo pipefail

ACCOUNT="${CF_ACCOUNT:-42f6031dde7b1a28c26aa6815192b08d}"
API="https://api.cloudflare.com/client/v4"
: "${CLOUDFLARE_API_TOKEN:?set CLOUDFLARE_API_TOKEN}"
cd "$(dirname "$0")/.."

name="${1:?usage: deploy.sh <lfm-a|lfm-b|lfmchat>}"
dir="workers/$name"
[ -f "$dir/settings.json" ] || { echo "missing $dir/settings.json"; exit 1; }
main="$(python3 -c "import json,os,sys;s=json.load(open('$dir/settings.json'));print(os.path.normpath(os.path.join('$dir',s.get('main','index.js'))))")"
bundle="$(dirname "$main")"
metadata="$(python3 -c "
import json
s = json.load(open('$dir/settings.json'))
print(json.dumps({k: s[k] for k in ('compatibility_date','compatibility_flags','bindings','observability') if k in s} | {'main_module': '$(basename "$main")'}))")"

files=(-F "index.js=@$main;type=application/javascript+module;filename=index.js")
shopt -s nullglob
# Upload ES module dependencies as well as WASM kernels; missing imports break Worker startup.
for module in "$bundle"/*.mjs; do
  files+=(-F "$(basename "$module")=@$module;type=application/javascript+module;filename=$(basename "$module")")
done
for wasm in "$bundle"/*.wasm; do
  files+=(-F "$(basename "$wasm")=@$wasm;type=application/wasm;filename=$(basename "$wasm")")
done

curl -fsS -X PUT -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" \
  -F "metadata=$metadata;type=application/json" "${files[@]}" \
  "$API/accounts/$ACCOUNT/workers/scripts/$name/content" | python3 -m json.tool
