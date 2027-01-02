# msctest

A boot image that only tests `shared/usb/usb_msc.asm`: no model, no kernel.

For each USB memory stick it finds, it reads the size and the first sector. It writes
**only** to a stick whose first sector begins with `llm.asm msctest`; any other stick,
including the one it booted from, is left as it is. On a marked stick it writes 37
sectors at sector 2048, flushes, reads them back, and checks that access past the end
is refused.

## QEMU

```sh
make test-msc
```

Builds the image and boots it with different sticks attached (marked, unmarked, both,
none, 4096-byte sectors, write-protected), comparing every disk image byte for byte
afterwards. A last case hangs one stick in the middle of a read and checks that its late
data does not land in another stick's buffer. Needs `qemu-system-x86_64`; no KVM, a few seconds.

## Real hardware

Use a stick whose contents do not matter. Mark it on Linux; **check the device name,
this overwrites the start of the disk**:

```sh
printf 'llm.asm msctest' | sudo dd of=/dev/sdX conv=fsync
```

`make msctest`, then boot `build/msctest.elf` from GRUB (`multiboot /msctest.elf`) with
the stick plugged into a root port (no hubs, no hotplug). A good run ends with:

```
drive 0: 15633408 sectors
  write ok
  flush ok
  read back ok
  PASS
msctest: done
```
