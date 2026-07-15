#!/usr/bin/env bash
set -euo pipefail

legacy_units=(
  zero-core.service
  zero-audio.service
  zero-tts.service
  zero-vision-service.service
  zero-vision-worker.service
)

sudo systemctl disable --now "${legacy_units[@]}" 2>/dev/null || true
for unit in "${legacy_units[@]}"; do
  sudo rm -f "/etc/systemd/system/${unit}"
done
sudo cp ./*.service /etc/systemd/system/
sudo systemctl daemon-reload
