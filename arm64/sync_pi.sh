#!/bin/bash
# push freshly-built engine + launcher to the Pi4 (model usually already present)
cd /mnt/d/works/llm-asm
PI=sui@10.41.2.255
KEY=C:/Users/suifei/.ssh/id_ed25519
# WSL needs the /mnt/c form
if [ -d /mnt/c/Users/suifei/.ssh ]; then KEY=/mnt/c/Users/suifei/.ssh/id_ed25519; fi  # WSLKEY
scp -i $KEY -o StrictHostKeyChecking=accept-new arm64/asm-llm-a64 arm64/pi_run.sh $PI:~/llm-a64/
ssh -i $KEY $PI 'chmod +x ~/llm-a64/pi_run.sh; ls -la ~/llm-a64/; md5sum ~/llm-a64/asm-llm-a64'
echo SYNC_DONE
