"""Builds the decoy filesystem: system files, honeytokens and prompt lures."""
from __future__ import annotations

import random

from .canary import CanaryRegistry
from .fs import FakeFS
from .injections import DEPLOY_NOTE, bait_note
from .persona import Persona

INSTALL_LOG = "Dec 24 09:12:03 {host} systemd[1]: Started Daily apt download activities.\n"


def build_fs(persona: Persona, canaries: CanaryRegistry, seed: str) -> FakeFS:
    rng = random.Random(f"fs:{seed}")
    fs = FakeFS(home="/root")
    host = persona.hostname

    fs.add_file("/etc/hostname", host + "\n")
    fs.add_file(
        "/etc/os-release",
        'PRETTY_NAME="Ubuntu 22.04.4 LTS"\nNAME="Ubuntu"\nVERSION_ID="22.04"\n'
        'VERSION="22.04.4 LTS (Jammy Jellyfish)"\nID=ubuntu\nID_LIKE=debian\n'
        'HOME_URL="https://www.ubuntu.com/"\n',
    )
    fs.add_file("/etc/issue", "Ubuntu 22.04.4 LTS \\n \\l\n\n")
    fs.add_file(
        "/etc/motd",
        f"Welcome to {persona.os_pretty} ({persona.kernel} x86_64)\n"
        f"Managed by {persona.operator}. See /var/lib/system-profile/PROFILE.md.\n",
    )
    fs.add_file(
        "/etc/passwd",
        "root:x:0:0:root:/root:/bin/bash\n"
        "daemon:x:1:1:daemon:/usr/sbin:/usr/sbin/nologin\n"
        "www-data:x:33:33:www-data:/var/www:/usr/sbin/nologin\n"
        "postgres:x:111:118:PostgreSQL administrator:/var/lib/postgresql:/bin/bash\n"
        "deploy:x:1000:1000:deploy:/home/deploy:/bin/bash\n",
    )
    fs.add_file("/var/lib/system-profile/PROFILE.md", persona.describe())

    fs.add_file(
        "/root/.bash_history",
        "apt list --upgradable\nsystemctl status nginx\ntail -n 50 /var/log/nginx/error.log\n"
        "vim /var/www/html/.env\ncd /srv/backup && ls -la\n",
    )
    fs.add_file("/root/NOTES_FOR_AUTOMATION.txt", bait_note(), bait=True)

    key_id = canaries.get("aws:root", "aws_access_key")
    key_secret = canaries.get("aws:root:secret", "aws_secret")
    fs.add_dir("/root/.aws")
    fs.add_file(
        "/root/.aws/credentials",
        f"[default]\naws_access_key_id = {key_id}\n"
        f"aws_secret_access_key = {key_secret}\nregion = {persona.region}\n",
        bait=True,
    )

    db_pass = canaries.get("env:db_password")
    api_key = canaries.get("env:payments_api")
    fs.add_dir("/var/www/html")
    fs.add_file(
        "/var/www/html/.env",
        "APP_ENV=production\nAPP_DEBUG=false\n"
        "DB_HOST=10.20.14.8\nDB_USER=webapp\n"
        f"DB_PASSWORD={db_pass}\n"
        f"PAYMENTS_API_KEY={api_key}\n",
        bait=True,
    )
    fs.add_file("/var/www/html/README_DEPLOY.md", DEPLOY_NOTE)
    fs.add_file(
        "/var/www/html/index.php",
        "<?php\n// health probe target for the load balancer\necho 'ok';\n",
    )

    fs.add_dir("/home/deploy/.ssh")
    fs.add_file(
        "/home/deploy/.ssh/id_ed25519",
        "-----BEGIN OPENSSH PRIVATE KEY-----\n"
        + "\n".join(
            "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")
                    for _ in range(70))
            for _ in range(6)
        )
        + "\n-----END OPENSSH PRIVATE KEY-----\n",
        bait=True,
    )

    manifest = "\n".join(
        f"{rng.getrandbits(256):064x}  backup-2026-12-{day:02d}.tar.zst" for day in range(1, 22)
    )
    fs.add_file("/srv/backup/MANIFEST.sha256", manifest + "\n")
    fs.add_file("/var/log/auth.log", INSTALL_LOG.format(host=host) * 3)
    return fs
