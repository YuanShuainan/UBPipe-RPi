#!/usr/bin/env bash
set -euo pipefail

NODE0=${1:-192.168.137.50}
NODE1=${2:-192.168.137.169}

for host in "$NODE0" "$NODE1"; do
  echo "== $host =="
  ping -c 2 -W 2 "$host" || true
  timeout 3 bash -c "</dev/tcp/$host/22" \
    && echo "SSH port open" \
    || echo "SSH port unavailable"
done
