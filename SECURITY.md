# Security Policy

## Private Vulnerability Reporting

Please report security issues privately through GitHub's **Report a vulnerability** workflow:

https://github.com/alesha-pro/llm.asm/security/advisories/new

Include the commit SHA, affected component, hardware or VM environment, reproduction steps, and observed impact. Keep exploit details inside the private advisory while the maintainers investigate and prepare a fix.

## Scope

Security reports are welcome for all code maintained in this repository:
- `00-engine/` (bare-metal UEFI loader, GPU runtime, Tiny C compiler/VM, network stack, static Linux GPU engines, SASS toolchain)
- `01-qwen3-inference/`, `02-baremetal-os/`, `03-minigpt-train/`, `04-ring1-kernel-surgeon/`, `05-ebpf-jev/`, `06-zero-app-os/`, and `shared/`
- Build scripts, exporters, and test harnesses

For vulnerabilities in vendor firmware blobs (such as NVIDIA GSP-RM), specify the exact firmware version and how it affects `llm.asm`.

## Current Bare-Metal `00-engine` Trust Boundary

- The local keyboard and COM1 serial console hold administrator authority over the bare-metal OS.
- The bare-metal HTTP listener on TCP port `8080` serves plaintext HTTP intended for an isolated, trusted LAN only. Do not expose port `8080` to untrusted networks; disable remote tool execution (`/tools`) when exposing the endpoint to untrusted clients.
- Hardware authentication and HTTP hardening for port `8080` are tracked for upcoming releases.
