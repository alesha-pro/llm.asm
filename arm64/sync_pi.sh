#!/bin/bash
# push freshly-built engine + launcher to a Pi 4 (model usually already present)
# usage: PI=<user@host> SSH_KEY=<path> bash arm64/sync_pi.sh
#   defaults: PI=sui@10.41.2.255, SSH_KEY from ~/.ssh/id_ed25519
set -euo pipefail
cd "$(dirname "$0")/.."
PI=${PI:-sui@10.41.2.255}
KEY=${SSH_KEY:-$HOME/.ssh/id_ed25519}
scp -i "$KEY" -o StrictHostKeyChecking=accept-new arm64/asm-llm-a64 arm64/pi_run.sh "$PI:~/llm-a64/"
ssh -i "$KEY" "$PI" 'chmod +x ~/llm-a64/pi_run.sh; ls -la ~/llm-a64/; md5sum ~/llm-a64/asm-llm-a64'
echo SYNC_DONE
