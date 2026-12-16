#!/usr/bin/env python3
"""Retire the 12 PFNs confirmed in DiamondHill's kernel logs for this boot."""

import argparse
import os
from pathlib import Path
import struct


BOOT_ID = "fca7475f-806a-448a-8e75-b35bd8822ffb"
PFNS_BY_NODE = {
    1: (0x13527DE1, 0x13527DE5, 0x13527DE9, 0x13527DED, 0x13527DF1, 0x13527DF5, 0x13527DF9, 0x13527DFD),
    0: (0x3F04FC3, 0x3F04FCF, 0x3F04FD7, 0x3F04FDF),
}
SYS_MEMORY = Path("/sys/devices/system/memory")
PAGE_BYTES = 4096
KPF_HWPOISON = 1 << 19
KPF_NOPAGE = 1 << 20
FLAG_SIZE = struct.calcsize("=Q")


def verified_pages():
    boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if boot_id != BOOT_ID or os.sysconf("SC_PAGE_SIZE") != PAGE_BYTES:
        raise SystemExit("Boot or page size changed. Recheck the physical addresses first.")

    block_size = int((SYS_MEMORY / "block_size_bytes").read_text(), 16)
    pages = []
    for node, pfns in PFNS_BY_NODE.items():
        for pfn in pfns:
            address = pfn * PAGE_BYTES
            block = f"memory{address // block_size}"
            node_link = Path("/sys/devices/system/node") / f"node{node}" / block
            if not node_link.is_symlink() or (SYS_MEMORY / block / "state").read_text().strip() != "online":
                raise SystemExit(f"Unexpected topology for {pfn:#x} on node {node}.")
            pages.append((node, pfn, address))
    return pages


def flags_for_pfn(fd, pfn):
    data = os.pread(fd, FLAG_SIZE, pfn * FLAG_SIZE)
    if len(data) != FLAG_SIZE:
        raise OSError(f"Short flag read for PFN {pfn:#x}")
    return struct.unpack("=Q", data)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Request soft offlining for the verified pages")
    args = parser.parse_args()
    pages = verified_pages()
    print(f"Verified {len(pages)} PFNs on boot {BOOT_ID}", flush=True)
    if not args.apply:
        for node, pfn, address in pages:
            print(f"NUMA {node} PFN {pfn:#x} physical address {address:#x}")
        return 0

    if os.geteuid() != 0:
        raise SystemExit("Run --apply with sudo on DiamondHill.")
    if Path("/proc/sys/vm/enable_soft_offline").read_text().strip() != "1":
        raise SystemExit("Soft offlining is disabled in this kernel.")

    offline = SYS_MEMORY / "soft_offline_page"
    poisoned = 0
    with Path("/proc/kpageflags").open("rb", buffering=0) as flags_file:
        for node, pfn, address in pages:
            label = f"NUMA {node} PFN {pfn:#x} physical address {address:#x}"
            try:
                before = flags_for_pfn(flags_file.fileno(), pfn)
                if before & KPF_HWPOISON:
                    poisoned += 1
                    print(f"{label} already HWPOISON", flush=True)
                    continue
                if before & KPF_NOPAGE:
                    print(f"{label} missing page", flush=True)
                    continue
                offline.write_text(f"{address:#x}\n", encoding="ascii")
                after = flags_for_pfn(flags_file.fileno(), pfn)
                if after & KPF_HWPOISON:
                    poisoned += 1
                    print(f"{label} verified HWPOISON", flush=True)
                else:
                    print(f"{label} HWPOISON flag absent after write", flush=True)
            except OSError as error:
                print(f"{label} failed ({error})", flush=True)

    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("HardwareCorrupted:"):
            print(line)
    print(f"Verified HWPOISON: {poisoned}/{len(pages)}", flush=True)
    return 0 if poisoned == len(pages) else 1


if __name__ == "__main__":
    raise SystemExit(main())
