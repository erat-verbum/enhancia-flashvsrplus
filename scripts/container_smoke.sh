#!/usr/bin/env bash
set -euo pipefail

image="${1:?usage: container_smoke.sh IMAGE}"
port="${SMOKE_PORT:-18080}"
tmp="$(mktemp -d)"
container="flashvsrplus-smoke-$$"

cleanup() {
    docker rm -f "$container" >/dev/null 2>&1 || true
    rm -rf "$tmp"
}
trap cleanup EXIT

mkdir -p "$tmp/input" "$tmp/output" "$tmp/state"
docker run -d --name "$container" -p "${port}:8080" \
    -v "$tmp/input:/input" \
    -v "$tmp/output:/output" \
    -v "$tmp/state:/state" \
    "$image" >/dev/null

for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
        echo "container health OK: $image"
        exit 0
    fi
    sleep 1
done

docker logs "$container" || true
echo "container failed health check: $image" >&2
exit 1
