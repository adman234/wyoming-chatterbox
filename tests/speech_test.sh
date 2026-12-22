#!/usr/bin/env bash
# Start IMAGE on the CPU and run speech_test.py against it.
# usage: speech_test.sh IMAGE [server options, e.g. --model turbo]
# HF_CACHE: folder that keeps the downloaded models. PYTHON: interpreter with tests/requirements.txt.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
image=$1
shift
[ $# -gt 0 ] || set -- --model nano
cache=${HF_CACHE:-$here/../hf-cache}
mkdir -p "$cache"
name=wyoming-chatterbox-speech-test

docker rm -f "$name" >/dev/null 2>&1 || true
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
docker run -d --name "$name" -p 127.0.0.1:10899:10800 -v "$here:/voice:ro" -v "$cache:/cache" "$image" \
  --uri tcp://0.0.0.0:10800 --voice-ref /voice/voice.ogg --device cpu "$@" >/dev/null

# the first start downloads the model
for _ in $(seq 600); do
  if docker logs "$name" 2>&1 | grep -q "Starting server"; then
    "${PYTHON:-python3}" "$here/speech_test.py" 10899 || { docker logs --tail 40 "$name"; exit 1; }
    exit 0
  fi
  [ "$(docker inspect -f '{{.State.Running}}' "$name")" = true ] || break
  sleep 2
done
echo "the server did not start"
docker logs --tail 60 "$name"
exit 1
