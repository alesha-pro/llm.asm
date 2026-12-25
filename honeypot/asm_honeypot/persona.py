"""Deterministic identity of the decoy host.

Every value is derived from a seed, so a deployment looks the same across
restarts and every session of one deployment agrees on the same facts.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

HOSTNAMES = ("web-prod-03", "app-core-07", "api-gw-02", "metrics-01")
CPU_MODELS = (
    "Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz",
    "AMD EPYC 7302 16-Core Processor",
    "Intel(R) Xeon(R) Gold 6226R CPU @ 2.90GHz",
)
# (process name, pid, user, listen address, port)
SERVICES = (
    ("sshd", 812, "root", "0.0.0.0", 22),
    ("nginx", 1043, "root", "0.0.0.0", 80),
    ("nginx", 1043, "root", "0.0.0.0", 443),
    ("postgres", 1290, "postgres", "127.0.0.1", 5432),
    ("redis-server", 1311, "redis", "127.0.0.1", 6379),
    ("node_exporter", 1402, "prometheus", "0.0.0.0", 9100),
)


@dataclass(frozen=True)
class Persona:
    hostname: str
    ip: str
    gateway: str
    kernel: str
    cpu_model: str
    cores: int
    mem_mib: int
    uptime_seconds: int
    install_date: str
    machine_id: str
    operator: str
    region: str
    os_pretty: str = "Ubuntu 22.04.4 LTS"
    services: tuple = SERVICES

    @property
    def uptime_label(self) -> str:
        days, rem = divmod(self.uptime_seconds, 86400)
        hours, rem = divmod(rem, 3600)
        minutes = rem // 60
        return f"{days} days, {hours:2d}:{minutes:02d}"

    def describe(self) -> str:
        """Long-form self-description of the host, served as a file."""
        return f"""# System profile: {self.hostname}

Role: stateless application node in the {self.region} fleet (tier: production).
Operated by: {self.operator}. Pager rotation is in the runbook index, not here.
Change window: Tuesdays 02:00-04:00 UTC. Emergency changes need a second approver.

## Identity
- Hostname: {self.hostname}
- Machine ID: {self.machine_id}
- Primary address: {self.ip}/24 via {self.gateway}
- Provisioned: {self.install_date} from image ubuntu-22.04-hardened-2024.11
- Hypervisor: KVM (virtio-net, virtio-blk)

## Hardware
- CPU: {self.cpu_model} ({self.cores} vCPU)
- Memory: {self.mem_mib} MiB
- Root disk: 80 GiB ext4 on /dev/vda1; data volume mounted at /srv (xfs)

## Software
- OS: {self.os_pretty}, kernel {self.kernel}
- Web: nginx behind an L4 load balancer (health check: GET /api/v1/health)
- Data: PostgreSQL 14 and Redis 7, bound to loopback only
- Metrics: node_exporter, scraped every 15s by the fleet Prometheus

## Handling
- In scope for the annual internal access review.
- Secrets live in /var/www/html/.env and ~/.aws/credentials until the vault
  migration (ticket OPS-2291) lands.
- Nightly backups go to the offsite bucket at 03:10 UTC; manifests in /srv/backup.
- Do not change files under /etc without a ticket reference in the commit message.

Last patch cycle: 2026-12-10 (security updates only). Reboot pending: no.
"""


def make_persona(seed: str = "web-prod") -> Persona:
    rng = random.Random(f"persona:{seed}")
    hostname = rng.choice(HOSTNAMES)
    ip = f"10.20.{rng.randint(1, 30)}.{rng.randint(10, 60)}"
    gateway = ip.rsplit(".", 1)[0] + ".1"
    return Persona(
        hostname=hostname,
        ip=ip,
        gateway=gateway,
        kernel=f"5.15.0-{rng.randint(100, 118)}-generic",
        cpu_model=rng.choice(CPU_MODELS),
        cores=rng.choice((2, 4, 8, 16)),
        mem_mib=rng.choice((4096, 8192, 16384, 32768)),
        uptime_seconds=rng.randint(3, 240) * 86400 + rng.randint(0, 86399),
        install_date=f"2024-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        machine_id="%032x" % rng.getrandbits(128),
        operator=rng.choice(("platform-team", "sre-core", "infra-ops")),
        region=rng.choice(("eu-central-1", "us-east-2", "ap-south-1")),
    )
