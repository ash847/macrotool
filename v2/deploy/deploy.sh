#!/usr/bin/env bash
# Deploy the hosted MacroTool V2 server to Fly.io from the COMMITTED code (uncommitted edits are not deployed).
#   v2/deploy/deploy.sh            # deploy HEAD
#   v2/deploy/deploy.sh --dry-run  # stage only, print what would be uploaded
# Needs flyctl, signed in (`fly auth login`). Secrets are set once with `fly secrets set` (v2/docs/hosting_setup.md).
set -euo pipefail
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

FOLDERS=(agentic analytics config data knowledge knowledge_engine pricing v2)
git -C "$ROOT" archive HEAD "${FOLDERS[@]}" | tar -x -C "$STAGE"
cp "$ROOT/v2/deploy/Dockerfile" "$ROOT/v2/deploy/fly.toml" "$ROOT/v2/deploy/requirements.txt" "$STAGE/"
echo "MacroTool V2 at $(git -C "$ROOT" rev-parse --short HEAD)" > "$STAGE/v2/RELEASE"

if [[ "${1:-}" == "--dry-run" ]]; then
  (cd "$STAGE" && find . -type f | sort | sed 's|^\./||' | awk -F/ '{print $1}' | uniq -c)
  if find "$STAGE" -iname '*secret*' -o -name '.env' -o -name 'secrets.toml' | grep -q .; then
    echo "REFUSING: a secrets-like file was staged"; exit 1
  fi
  echo "dry run: nothing deployed"; exit 0
fi

cd "$STAGE"
fly deploy --config fly.toml --env "MACROTOOL_V2_RELEASE=$(git -C "$ROOT" rev-parse --short HEAD)"
