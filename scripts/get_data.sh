#!/usr/bin/env bash
# Fetch the Server Machine Dataset (SMD) from the OmniAnomaly repository (MIT).
set -euo pipefail
DEST="$(dirname "$0")/../data/raw"
mkdir -p "$DEST"
if [ -d "$DEST/ServerMachineDataset" ]; then
  echo "SMD already present at $DEST/ServerMachineDataset"; exit 0
fi
TMP="$(mktemp -d)"
git clone --depth 1 https://github.com/NetManAIOps/OmniAnomaly.git "$TMP/OmniAnomaly"
cp -R "$TMP/OmniAnomaly/ServerMachineDataset" "$DEST/"
rm -rf "$TMP"
echo "SMD fetched to $DEST/ServerMachineDataset"
