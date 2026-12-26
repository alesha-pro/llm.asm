#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
image=debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0
# Fail fast before the expensive container phase if a previous (e.g. sudo)
# run left root-owned artifacts this run cannot overwrite.
for f in vmlinuz initrd config root.ext4; do
  if [ -e "$f" ] && [ ! -w "$f" ]; then
    echo "build.sh: $f exists and is not writable by $(id -un); remove it or re-run with the same privilege mode" >&2
    exit 1
  fi
done
# Bind a private, relabeled copy of the host CA bundle: the canonical path is
# a symlink (unresolvable inside rootless containers) and SELinux denies
# container_t reads of tls_ca_cert_t without the z label.
host_ca=""
for p in /etc/ssl/certs/ca-certificates.crt /etc/pki/tls/certs/ca-bundle.crt /etc/ssl/ca-certificates.crt; do
  [ -f "$p" ] && host_ca=$(readlink -f "$p") && break
done
[ -n "$host_ca" ] || { echo "build.sh: no host CA bundle found" >&2; exit 1; }
ca_bundle=$(mktemp "${TMPDIR:-/tmp}/host-ca-XXXXXX.pem")
# Install the full cleanup trap immediately: any failure below must not leak
# the temp CA copy (or a created container / staging dir).
cleanup() {
  [ -n "${cid:-}" ] && docker rm "$cid" >/dev/null 2>&1 || true
  [ -n "${stage:-}" ] && ${SUDO:-}rm -rf "$stage" 2>/dev/null || true
  rm -f "$ca_bundle"
}
trap cleanup EXIT
cp "$host_ca" "$ca_bundle"
chmod 0644 "$ca_bundle"
cid=$(docker create -v "$ca_bundle":/tmp/host-ca.pem:ro,z "$image" sh -ec '
  sed -i s,http://deb.debian.org,https://deb.debian.org,g /etc/apt/sources.list.d/debian.sources
  apt-get -o Acquire::https::CaInfo=/tmp/host-ca.pem update
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o Acquire::https::CaInfo=/tmp/host-ca.pem install -y --no-install-recommends ca-certificates linux-image-amd64 initramfs-tools busybox clang llvm bpftool libbpf-dev gcc libc6-dev make pkg-config python3 libjson-c-dev libelf-dev zlib1g-dev iproute2 tcpdump
  k=$(ls /lib/modules | sort -V | tail -1)
  update-initramfs -u -k "$k"
  apt-get clean
')
docker start -a "$cid"
test "$(docker inspect -f '{{.State.ExitCode}}' "$cid")" = 0
# sudo preserves root ownership in the export; when passwordless sudo is
# unavailable (rootless/CI hosts) everything below also works unprivileged
# because the artifacts are image files read by qemu as the build user.
if sudo -n true 2>/dev/null; then SUDO=sudo; else SUDO=; fi
stage=$(mktemp -d -p "${SCRATCH_DIR:-${TMPDIR:-/tmp}}")
docker export "$cid" | ${SUDO:+$SUDO }tar -xp -C "$stage"
if [ -z "$SUDO" ]; then
  # tar as non-root keeps setuid bits but drops root ownership; the resulting
  # setuid-1000 binaries make root DROP privileges on exec (euid:=file owner),
  # e.g. /bin/mount -> "must be superuser" for every mount. The guest needs no
  # privilege escalation, so clear the bits instead of faking root ownership.
  find "$stage" -xdev -perm /6000 -exec chmod a-s {} +
  # Post-condition: never ship setuid/setgid binaries silently (the guard
  # above must fail loudly, not be swallowed). Command substitution, not a
  # pipe: `find | grep -q .` inverts under pipefail at scale (grep -q exits
  # early, find gets SIGPIPE) — C2 post-fix review, finding N1.
  remaining=$(find "$stage" -xdev -perm /6000 -print -quit)
  if [ -n "$remaining" ]; then
    echo "build.sh: setuid/setgid bits remain in the export after strip" >&2
    exit 1
  fi
fi
k=$(ls "$stage/lib/modules" | sort -V | tail -1)
[ -n "$k" ] || { echo "build.sh: no kernel modules in export" >&2; exit 1; }
for opt in BPF_LSM DEBUG_INFO_BTF BPF_JIT CGROUPS; do grep -x "CONFIG_$opt=y" "$stage/boot/config-$k"; done
${SUDO:+$SUDO }install -m644 "$stage/boot/vmlinuz-$k" vmlinuz
${SUDO:+$SUDO }install -m644 "$stage/boot/initrd.img-$k" initrd
${SUDO:+$SUDO }install -m644 "$stage/boot/config-$k" config
${SUDO:+$SUDO }install -m755 guest-init "$stage/jev-init"
# Build the image at a temp name and swap atomically: a failed mkfs must not
# destroy the last-known-good root.ext4.
rm -f root.ext4.new
truncate -s 5G root.ext4.new
${SUDO:+$SUDO }mkfs.ext4 -q -F -d "$stage" root.ext4.new
mv -f root.ext4.new root.ext4
