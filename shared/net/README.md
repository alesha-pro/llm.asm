# shared/net - network cards and a minimal IP stack

Polled, no interrupts, static or DHCP addressing. A kernel calls `nic_init`, then `net_init` (or
`dhcp_acquire`), then sends and receives UDP
datagrams. Written so any kernel in this tree can use it; 02 is the first (`NET=1`).

```
dhcp.asm        DHCPv4 client: acquire, renew when the owner next asks (dhcp_refresh)
tokxfer.asm     blob GET / PUT over UDP (stop-and-wait, 1 KiB chunks); host side is tools/tokhost.py
netstack.asm    ARP (answers, announces, a 16-entry cache), ICMP echo replies, UDP send and receive
nic.asm         picks the first card that answers and gives the stack one interface
drivers/        one file per chip family (below); usb_ecm.asm is a USB class driver
```

`nic_init(tsc_mhz)` tries the drivers in the table at the end of `nic.asm`, in order, and stops at the
first that finds a card (PCI cards, then a USB adapter). `nic_skip_pci` set non-zero skips the ones marked PCI and goes straight to the USB adapter. The stack talks only to
`nic_send` / `nic_recv` / `nic_link` / `nic_mac`, so it does not know which card it is on.

A new card is one file in `drivers/` that exports `NAME_init`, `NAME_link`, `NAME_send`, `NAME_recv` and a
6-byte `NAME_mac`, plus one `NIC NAME, 1` line (1 = PCI) in the table.

### Writing or porting a driver

`shared/pci/pci.asm` (usable by any PCI or PCIe driver, not only network ones) does the config space,
`pci_scan_start` / `pci_scan_next` (find the device by vendor and device id), `pci_enable`,
`pci_bar` / `pci_bar_io` and the capability list. `nicutil.asm` adds what a NIC driver needs on top:
`nic_map` (an uncached virtual address for a BAR) and `nic_udelay`. A driver adds only its chip.
The rules a driver follows:

- `NAME_init(edi = tsc_mhz)` returns 0 when it found and started a card, any other value if not, and must
  leave nothing half-set (`nic_init` then tries the next driver). Keep `rbx`, `rbp` and `r12`-`r15`.
- `NAME_send(rdi = frame, esi = len)` returns 0 or -1 and does not block. `NAME_recv(rdi = buf, esi = max)`
  returns the length, 0 for none, and never copies more than `max`. Frames are 14-byte Ethernet header to payload,
  no FCS. Everything is polled: no interrupts.
- Rings and buffers live in the driver's `.bss`, which must be below 4 GiB.
- Device registers go through `nic_map`, never through a PML4 slot of the driver's own: `nicutil.asm` owns one
  (4) for all drivers and maps each page once.
- A USB adapter is not PCI: it is a class driver on `shared/usb/xhci.asm` (see `usb_ecm.asm`) and its table
  row says `0`.

## Drivers (`drivers/`)

| File | Cards | Verified |
|---|---|---|
| `r8169.asm` | Realtek RTL8168g / 8111g (XID 0x4c0), RTL8168gu (0x509), RTL8168h / 8111h / 8168M (0x541, 0x6c0) | 8168g on real hardware: gigabit link, ping. gu and h use the Linux sequences, never run on a chip |
| `e1000.asm` | Intel 8254x family (QEMU's `-device e1000`), 82574L IDs | QEMU only |
| `rtl8139.asm` | RTL8139 and register-compatible clones (10/100, port I/O only) | QEMU only |
| `virtio_net.asm` | virtio-net, legacy (1af4:1000) and modern (1af4:1041) interfaces | QEMU only (both interfaces) |
| `usb_ecm.asm` | USB Ethernet adapters with a CDC-ECM configuration, on an xHCI root port (class driver on `shared/usb/xhci.asm`) | TP-Link UE300 (2357:0601, RTL8153, SuperSpeed) on real hardware: ARP, 30 of 30 pings with a 500-byte payload, 0% loss, with an earlier build. QEMU: see below |
| `xhci_drivers_net.asm` | the class driver table for a kernel with a USB keyboard / mouse and an adapter | - |

## What a consumer provides

- `pml4_table`: the kernel's identity-mapped PML4. `nicutil.asm` maps the cards' registers uncached through
  slot 4 (`0x200_0000_0000`). Keep it free.
- An image below 4 GiB: DMA rings and buffers are in `.bss`.
- Calibrated TSC rate (`tsc_mhz`, 0 = unknown: the delays then use port 0x80 reads).

## Limits

Nothing runs in the background, so a DHCP lease is renewed only when the owner calls `dhcp_refresh`,
and an idle machine's lease can run out. No address conflict probe. One card; one bound UDP port; one received
datagram queued; no IP fragmentation or options; UDP checksums not generated or checked (IPv4 header and
ICMP checksums are checked); virtio-net and the USB driver cap frames at 1514 bytes; no multicast.
The USB adapter must be on a root port (no hubs), with one adapter at a time, and have a CDC-ECM
configuration. It has to be plugged in when the kernel boots (the USB code has no hotplug). The address is set by the caller: `net_init(ip, gateway, mask, tsc_mhz)`, or by `dhcp_acquire`.

## Security

For a trusted LAN only. The stack authenticates nothing, and ARP is unauthenticated, as everywhere.
Token logs (the conversation) cross the network readable. `tokxfer` takes replies only from the
configured host and port, which a forged source address defeats; `tools/tokhost.py` answers anyone
unless started with `--allow ADDR`.
With DHCP, whoever answers first chooses the address and the gateway; replies are taken only from the
server that was asked, which a forged source address defeats.
Malformed frames were tested by fuzzing `netstack`, `dhcp` and `tokxfer` in a user program (about 24 million mutated or random
frames, with inaccessible pages after the output buffers: no crash, overrun or hang); the drivers'
descriptor handling was only read, not fuzzed. The USB class drivers' descriptor parsing was fuzzed
(2 million mutated or random configurations each for `usb_ecm` and the HID driver, against a stub of the
controller code); the controller code was reviewed by reading only.

## Testing without hardware

QEMU models the PCI cards (`-device e1000`, `e1000e`, `rtl8139`, `virtio-net-pci`, with
`disable-legacy=on` for the modern interface). A UDP socket netdev
(`-netdev socket,udp=127.0.0.1:7001,localaddr=127.0.0.1:7002`) lets a script send raw Ethernet frames
and check the replies, which is how ARP, ICMP and bulk transfers were checked. There is no QEMU model of
the RTL8168 or of the Intel I2xx parts.

With QEMU 5.2, `usb-net` (behind `qemu-xhci`) holds a transmitted frame of 64 bytes or more until a
shorter one follows, so large frames, DHCP and anything bulk fail there; the same traffic works over a
real adapter. Small frames (ARP, a ping with an 18-byte payload) work.

`nettest/` is a boot image that only tests these drivers, for debugging on real hardware: `make nettest`.
