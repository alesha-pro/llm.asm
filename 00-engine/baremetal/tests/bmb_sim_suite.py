"""QEMU proofs for BM-B without a GPU. Run from 00-engine/baremetal.

usage: bmb_sim_suite.py [--fw 610] [--only NAME ...]

Builds each case with make (test seams via BMB_DEFS, separate BMB_TAG
directories), boots it with tests/bmb_qemu.py and checks the exit kind and
one transcript line per case. Transcripts: build/qemu/<case>.log.
  nogpu-iso, nogpu-img  hardware S2 image, no NVIDIA device: X0
  s2 ... s7             SIM images (edu device), each step's normal end
  iommu-s3              SIM S3 behind intel-iommu (VT-d)
  fault-N               SIM S7 with BMB_FAULT=N: the matching exit path
  s7, fault-8..11/16-18 SIM plain S7 = RAM log (BMB_LOG, BMB_LOG_BASE_S=0, so
                        the codes are the probe7 ones): no console output from
                        the B8 LOG marker to the replay; every way out of B8
                        unloads (B10) and turns bus master off (B12); the
                        replay shows every page of the buffer, then the final
                        screen holds B10 on (unload reply, MAILBOX0, CPUCTL,
                        WPR2, FSP scratch, queues, PCI command) and the buffer
                        summary; the guest resets at the outcome's time.
  log-overflow          fault 17 with an 8 KiB buffer (4 KiB kept for B10 on):
                        the head is kept, the drop is counted, B10-B12 survive,
                        and kept + dropped bytes equal the fault-17 run's
  log-stuck-*           watchdog codes: stuck in the replay (pass 100 + 160),
                        stuck in B8 or in B10 (180)
  s8, s8-fault-24/25    SIM plain S8 (M1, RAM log): RM objects over GSP RPC after
                        INIT_DONE (static info, client, device, subdevice, name and
                        arch readback, device info runlists, external VAS, free),
                        then the S7 unload; a failed alloc (24) or a missing
                        control reply (25) still frees the client and unloads,
                        and resets at the M1-failed code (180 with base 0)
  probe-*               SIM S6 BMB_PROBE=1: no console output from the B8 marker
                        to the exit screen and after it, no BAR0 access while
                        silent, and the guest reset at the outcome's time after
                        the marker (pass 20, nonzero 40, timeout 60, error
                        event 80; watchdog 120 when stuck before the exit
                        screen, 240 when stuck in B8)
  probe7-*              SIM S7 BMB_PROBE=1: the same checks over B8 to X2, with
                        the S7 codes (init nonzero 40, timeout 60, error event
                        80, unload ok 100, unload reply nonzero 120, no unload
                        reply 140, not halted 160; watchdog 180 when stuck in B8
                        or in B10, 260 when stuck before the pass exit screen).
                        The BAR0 accesses from B8 on (count and hash) equal the
                        plain S7 run of the same fault, and are all made while
                        silent; init failures make none. --only adds the twins.
"""
import concurrent.futures
import os
import threading
import re
import shutil
import subprocess
import sys
from pathlib import Path

fw = sys.argv[sys.argv.index("--fw") + 1] if "--fw" in sys.argv else "610"
synth = "--synth" in sys.argv
jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 1
if "--only" in sys.argv:
    idx = sys.argv.index("--only") + 1
    only = [x for x in sys.argv[idx:] if not x.startswith("--")]
else:
    only = None
SIM = "-DBMB_SIM -DBMB_HOLD_S=2"
SIM7 = SIM + " -DBMB_LOG_BASE_S=0"     # plain S7 is the RAM log image; probe7 code times
cases = [
    ("nogpu-iso", 2, "", "", "bmb.iso", [], "X0", "No GB202"),
    ("nogpu-img", 2, "", "", "bmb.img", [], "X0", "No GB202"),
    ("s2", 2, "-sim", SIM, "bmb.iso", ["--edu"], "X0", "S2 dry run done"),
    ("s3", 3, "-sim", SIM, "bmb.iso", ["--edu"], "X0", "PCI command after restore 0003"),
    ("s4", 4, "-sim", SIM, "bmb.iso", ["--edu"], "X1", "S4 done"),
    ("s6", 6, "-sim", SIM, "bmb.iso", ["--edu"], "X1", "S6 done"),
    ("iommu-s3", 3, "-sim", SIM, "bmb.iso", ["--edu", "--iommu"], "X0", "PCI command after restore 0003"),
]
faults = {
    1: ("X0", "FSP boot not complete after 5 s"), 2: ("X0", "WPR2 already up"),
    3: ("X1", "no FSP reply in 5 s"), 4: ("X1", "FSP reply rejected"),
    5: ("X1", "target mask not released in 4 s"), 6: ("X1", "lockdown not released in 4 s"),
    7: ("X1", "X1: FMC error"),
    12: ("X0", "sha256 MISMATCH"), 13: ("X0", "memory decode on and bus master off"),
    14: ("X0", "architecture is not 0x1B"), 15: ("X1", "write refused by the allow-list"),
    19: ("X0", "X0: sysmem flush read-back differs; no FSP write made."),
    20: ("X0", "X0: sysmem flush write refused by the allow-list; no FSP write made."),
}
# Flush page (13-bmb-gsp-log-decode change 1): B0 value, HI then LO before the first FSP write, read-back.
FLUSH_OK = ["FLUSH B0 lo 00000000 hi 00000000",
            "B4 sysmem flush page: HI 0x8A1D5C then LO 0x8A1D58 = D11 device address",
            "FLUSH ok: read-back equals the D11 device address.",
            "SIM: flush page programmed HI then LO with the D11 device address before the first FSP write.",
            "8A1D58=D11lo 8A1D5C=D11hi", "IOMMU: device address == host address for all 11 buffers."]
NO_FSP = ["B4 COT to FSP", "COT sent", "SIM: FSP took", "SIM: flush page"]
# Fault 17 full log dump (13-bmb-gsp-log-decode change 2): every page, in order, one record per line.
DUMP_HEAD = ["LIBOS put: INIT=C8 INTR=0 RM=16 MNOC=0 DBG=0 ROOT=0 RMON=0 KRNL=26"]
DUMP_KRNL = ["LOGKRNL put 26, 38 qwords, 7 records, page 1/{t}",
             "0000 3 3 134909A 134909A | 0106000000001D60 C0C4F6D00000",
             "0006 3 3 1959974 1959974 | 0106000000001D60 C0C4F6DF5520",
             "001E 3 3 14253EC 14253EC | 0106000000001D60 C0C4F767EA20",
             "0024 | 0102000000001C70 C0C4F783D7A0"]
DUMP_RM = ["LOGRM put 16, 22 qwords, 4 records, page 2/{t}",
           "0000 ? DEADBEEF00000001 7FAD000000000002 7FAD000000000003",
           "0003 40 | 03030000002BAA48 C0C4F6D00100",
           "0006 123456789ABCDEF FEDCBA9876543210 1111111111111111 2222222222222222",
           "    3333333333333333 4444444444444444 | 0308000000388400 C0C4F6D00200",
           "000E 1A43 C97758 C7D328 1A430 | 0306000000388308 C0C4F7827960",
           "0014 | 0302000000388200 C0C4F7827A20"]
DUMP17 = DUMP_HEAD + ["Log dump: 5 pages (KRNL 1 RM 1 INIT 3), hold 2 s each, key = next page."] + \
    [l.format(t=5) for l in DUMP_KRNL + DUMP_RM] + \
    ["LOGINIT put C8, 200 qwords, 50 records, page 3/5", "0000 1AEA000 1AEA000 | 0204000000003F68 C0C4F76B0000",
     "004C 1AEA130 1AEA130 | 0204000000003F68 C0C4F76B0E40", "page 4/5",
     "0050 1AEA140 1AEA140 | 0204000000003F68 C0C4F76B0F00", "page 5/5",
     "00C4 1AEA310 1AEA310 | 0204000000003F68 C0C4F76B24C0"]
DUMP17_CAP = DUMP_HEAD + ["Log dump: 3 pages (KRNL 1 RM 1 INIT 1), hold 2 s each, key = next page."] + \
    [l.format(t=3) for l in DUMP_KRNL + DUMP_RM] + \
    ["LOGINIT put C8, 200 qwords, 50 records, page 3/3, oldest 30 lines cut",
     "0078 1AEA1E0 1AEA1E0 | 0204000000003F68 C0C4F76B1680", "00C4 1AEA310 1AEA310 | 0204000000003F68 C0C4F76B24C0"]
# Extra transcript checks per case: (lines that must appear, lines that must not).
extra = {
    "s4": (FLUSH_OK, ["SIM: flush page not programmed"]),
    "s6": (FLUSH_OK + ["B0 ok", "B6 ok", "FSP scratch group 2: 00000000 00000000 00000000 00000000","event 101C len 00000021 result 00000000 lockdown 01",
            "event 101C len 00000021 result 00000000 lockdown 00",
            "event 100C len 00000038 result 00000000 eng 00000000 size 00000010",
            " 50 4D 55 20 69 6E 69 74 3A 20 73 69 6D 20 6F 6B  |PMU init: sim ok|",
            " HWCFG2 00000000 CPUCTL 00000080 MAILBOX0 00000000 MAILBOX1 00000000",
            "WPR2_HI pfb 0x1FA828 00000000 hubmmu 0x88A828 0001FFE0",
            "CMDQ wptr 00000002 GSP rptr 00000002 STATQ wptr 00000004 CPU rptr 00000004"], []),
    "fault-19": (["FLUSH B0 lo 00000000 hi 00000000", "FLUSH read back lo", "W0002 D00",
                  "Attributes Disable BUS_MASTER status 0000000000000000", "PCI command after restore 0003"],
                 NO_FSP + ["FLUSH ok"]),
    "fault-20": (["DENIED write +8A1D58=", "W0000 D01", "PCI command after restore 0003"],
                 NO_FSP + ["FLUSH wrote", "FLUSH ok"]),
}
for n, (ex, text) in faults.items():
    cases.append((f"fault-{n}", 7, f"-sim-f{n}", f"{SIM7} -DBMB_FAULT={n}", "bmb.iso", ["--edu"], ex, text))
# Plain S7 = RAM log: (name, extra defs, outcome or None, reset s, replay lines, final screen lines, never).
B11_HALTED = [" HWCFG2 00000000 CPUCTL 00000010 MAILBOX0 80000000 MAILBOX1 00000000"]
LOG_MARK = "B8 LOG: console unused from here until GSP is unloaded."
LOG_KEY = ["S7 RAM log: from the B8 LOG line to the GSP unload the console is not used;",
           "  40 GSP_INIT_DONE result nonzero   60 no GSP_INIT_DONE in 10 s",
           "  80 other failure in B8            100 unload ok, GSP halted, BM off",
           "  120 unload reply result nonzero    140 no unload reply in 10 s",
           "  160 other failure after INIT_DONE  180 watchdog: stuck before replay",
           "  200-320 watchdog: stuck in the replay (T + 160). Codes 20 s apart:"]
B10_OK = ["B10 unload", "SIM: doorbell 2 (unload path).", "unload reply result 00000000", "MAILBOX0 80000000 suspended",
          "RISC-V CPUCTL 00000010 halted", "B10 ok: unload reply result 0, GSP suspended, RISC-V halted.",
          "B11 post-unload reads"]
B12 = ["Attributes Disable BUS_MASTER status 0000000000000000", "PCI command after restore 0003"]
B10_FAIL = ["X1: unload did not complete."] + B12
DUMP17_LOG = [l.replace(", hold 2 s each, key = next page.", ".") for l in DUMP17]
DUMP17_CAP_LOG = [l.replace(", hold 2 s each, key = next page.", ".") for l in DUMP17_CAP]
log_cases = [
    ("s7", "", "unload ok, GSP halted, bus master off", 100,
     FLUSH_OK + ["B0 ok", "B6 ok", "event 101C len 00000021 result 00000000 lockdown 01",
                 " 50 4D 55 20 69 6E 69 74 3A 20 73 69 6D 20 6F 6B  |PMU init: sim ok|",
                 "GSP_INIT_DONE result 00000000", "B9 report",
                 "CMDQ wptr 00000002 GSP rptr 00000002 STATQ wptr 00000004 CPU rptr 00000004"],
     B10_OK + B11_HALTED + ["CMDQ wptr 00000003 GSP rptr 00000003 STATQ wptr 00000005 CPU rptr 00000005"] + B12 +
     ["X2: GSP halted, bus master off; freeing buffers."], ["X1: unload did not complete."]),
    ("fault-8", "-DBMB_FAULT=8", "no GSP_INIT_DONE in 10 s", 60,
     ["X1: no GSP_INIT_DONE in 10 s.", "LIBOS put: INIT=0 INTR=0 RM=0 MNOC=0 DBG=0 ROOT=0 RMON=0 KRNL=0",
      "Log dump: 3 pages (KRNL 1 RM 1 INIT 1).", "LOGKRNL put 0, 0 qwords, 0 records, page 1/3",
      "LOGRM put 0, 0 qwords, 0 records, page 2/3", "LOGINIT put 0, 0 qwords, 0 records, page 3/3", "(empty)"],
     B10_OK + B12, ["B9 report", "X2:"]),
    ("fault-9", "-DBMB_FAULT=9", "other failure in B8", 80, ["CPU sequencer refused"], ["B10 unload"] + B12,
     ["B9 report", "X2:"]),
    ("fault-16", "-DBMB_FAULT=16", "other failure in B8", 80, ["event 1006", " errString: sim os error log"],
     ["B10 unload"] + B12, ["B9 report", "X2:"]),
    ("fault-17", "-DBMB_FAULT=17", "GSP_INIT_DONE result nonzero", 40,
     ["GSP_INIT_DONE result 00000040", " HWCFG2 8187A7F7 CPUCTL 00000010 MAILBOX0 80000000 MAILBOX1 00000000",
      "WPR2_HI pfb 0x1FA828 00000000 hubmmu 0x88A828 00000000",
      "CMDQ wptr 00000002 GSP rptr 00000002 STATQ wptr 00000005 CPU rptr 00000005", "eng 00000000 size 00000028",
      "|ABCDEFGHIJKLMNOP|", "|QRSTUVWXYZabcdef|"] + DUMP17_LOG,
     B10_OK + B12, ["B9 report", "ghij", "lines cut", "X2:", "RAM log full"]),
    ("fault-17-cap", "-DBMB_FAULT=17 -DDUMP_MAX_PAGES=3", "GSP_INIT_DONE result nonzero", 40, DUMP17_CAP_LOG,
     B10_OK + B12, ["0074 1AEA1D0", "records, page 4/", "X2:"]),
    ("log-overflow", "-DBMB_FAULT=17 -DPROBE_BUF=8192", "GSP_INIT_DONE result nonzero", 40,
     DUMP17_LOG[:-3] + ["RAM log full before B10: "], B10_OK + B12, ["00C4 1AEA310", "X2:"]),
    ("fault-10", "-DBMB_FAULT=10", "no unload reply in 10 s", 140, ["GSP_INIT_DONE result 00000000", "B9 report"],
     ["B10: no unload reply in 10 s.", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000010 halted",
      "CMDQ wptr 00000003 GSP rptr 00000003 STATQ wptr 00000004 CPU rptr 00000004"] + B10_FAIL,
     ["B10 ok", "B11 post-unload reads", "X2:"]),
    ("fault-11", "-DBMB_FAULT=11", "other failure after GSP_INIT_DONE 0", 160, ["B9 report"],
     ["unload reply result 00000000", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000080 not halted after 4 s"]
     + B10_FAIL, ["B10 ok", "B11 post-unload reads", "X2:"]),
    ("fault-18", "-DBMB_FAULT=18", "unload reply result nonzero", 120, ["B9 report"],
     ["unload reply result 00000065", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000010 halted"] + B10_FAIL,
     ["B10 ok", "B11 post-unload reads", "X2:"]),
    ("log-stuck-exit", "-DBMB_FAULT=21", None, 260, [], [], []),
    ("log-stuck-b8", "-DBMB_FAULT=22", None, 180, [], [], []),
    ("log-stuck-b10", "-DBMB_FAULT=23", None, 180, [], [], []),
]
LOG_KEY8 = [LOG_KEY[0].replace("S7 RAM log", "S8 RAM log")] + LOG_KEY[1:5] + [
    "  180 M1 RM objects failed (unload ok; M1 PASS shows as 100)",
    "  200-340 watchdog: stuck in the replay (T + 160). Codes 20 s apart:"]
M1_START = ["M1 RM objects over GSP RPC", "FB length 0000000800000000", "name NVIDIA GeForce RTX 5090",
            "internal client C1D00001 device C1D00002 subdevice C1D00003",
            "FB region 0 base 0000000000000000 limit 00000007BFFFFFFF reserved 0000000000000000 prot 0",
            "FB region 1 base 00000007C0000000 limit 00000007FFFFFFFF reserved 0000000000000000 prot 1",
            "alloc class 0000 handle C1000001", "alloc class 0080 handle C1000002"]
M1_PASS = M1_START + ["alloc class 2080 handle C1000003", "control 20800110",
                      "name NVIDIA GeForce RTX 5090 (static info: same)", "arch 01B0 impl 02 rev A1",
                      "engine type 13 runlist 04 NVDEC0", "engine type 01 runlist 01 GR0", "engine type 09 runlist 02 CE0",
                      " runlist GR0 00000001 COPY0 00000002", "alloc class 90F1 handle C1000004", "client freed.",
                      "M1 ok: client, device, subdevice, VAS allocated; name and arch read back; client freed."]
M1_NEVER = ["SIM: unload with RM objects still allocated.", "SIM: RPC function not modelled"]
M1_FAIL_OUT = "M1 failed; unload ok, GSP halted, bus master off"
log_cases += [
    ("s8", "", "unload ok, GSP halted, bus master off", 100, M1_PASS,
     ["M1 PASS (RM objects, readback, free). runlist GR0 00000001 COPY0 00000002"] + B10_OK + B12 +
     ["X2: GSP halted, bus master off; freeing buffers."], M1_NEVER + ["M1 FAIL"]),
    ("s8-fault-24", "-DBMB_FAULT=24", M1_FAIL_OUT, 180, M1_START + [" status 00000022", "M1 FAIL at step 3", "client freed."],
     ["M1 FAIL step 3 status 00000022"] + B10_OK + B12 + ["X2: GSP halted, bus master off; freeing buffers."],
     M1_NEVER + ["M1 ok", "alloc class 2080"]),
    ("s8-fault-25", "-DBMB_FAULT=25", M1_FAIL_OUT, 180,
     M1_START + ["control 20801112", "M1: no reply in 10 s, function 004C", "M1 FAIL at step 7", "client freed."],
     ["M1 FAIL step 7 status 00000000"] + B10_OK + B12 + ["X2: GSP halted, bus master off; freeing buffers."],
     M1_NEVER + ["M1 ok", "alloc class 90F1"]),
    ("s8-fault-26", "-DBMB_FAULT=26", M1_FAIL_OUT, 180,
     M1_START + ["M1 FAIL at step 3", "client freed."],
     ["M1 FAIL step 3 status 00000000"] + B10_OK + B12 + ["X2: GSP halted, bus master off; freeing buffers."],
     M1_NEVER + ["M1 ok", "alloc class 2080"]),
]
LOG_NEVER = ["Exit X1", "Exit X2", "ResetSystem(EfiResetCold)", "Holding for capture", "Returning EFI_SUCCESS",
             "hold 2 s each"]
for name, defs, _, reset_s, *_ in log_cases:
    tag = "-sim" if name in ("s7", "s8") else f"-sim-log-{name}"
    cases.append((name, 8 if name.startswith("s8") else 7, tag, f"{SIM7} {defs}".strip(), "bmb.iso",
                  ["--edu", "--leds", "--mark", LOG_MARK, "--timeout", str(reset_s + 60)], "log", ""))
# BMB_PROBE=1 cases: (name, BMB_FAULT, exit screen outcome or None, reset s after the marker, buffer lines).
PROBE_MARK = "B8 PROBE: console silent from here to the cold reset."
PROBE_KEY = ["PROBE image: no console output from the B8 PROBE line to the cold reset.",
             "   20 GSP_INIT_DONE result 0         40 GSP_INIT_DONE result nonzero",
             "   60 no GSP_INIT_DONE in 10 s       80 other failure after B8 start",
             "  120/140/160/180 watchdog: CPU stuck in the exit screen (outcome + 100)",
             "  240 watchdog: CPU stuck before B8 exit (no console, no GPU access)"]
PROBE_EVENTS = ["event 101C len 00000021 result 00000000 lockdown 01",
                "event 100C len 00000038 result 00000000 eng 00000000 size 00000010",
                " 50 4D 55 20 69 6E 69 74 3A 20 73 69 6D 20 6F 6B  |PMU init: sim ok|"]
probe_cases = [
    ("probe-pass", 0, "GSP_INIT_DONE result 0", 20, PROBE_EVENTS + ["GSP_INIT_DONE result 00000000"]),
    ("probe-nonzero", 17, "GSP_INIT_DONE result nonzero", 40,
     PROBE_EVENTS + ["B8: GSP-RM init failed, NV_STATUS 00000040",
                     "CMDQ wptr 00000002 GSP rptr 00000002 STATQ wptr 00000005 CPU rptr 00000005",
                     "LIBOS put: INIT=C8 INTR=0 RM=16 MNOC=0 DBG=0 ROOT=0 RMON=0 KRNL=26",
                     "Log dump: 5 pages (KRNL 1 RM 1 INIT 3), hold 2 s each, key = next page.",
                     "LOGKRNL put 26, 38 qwords, 7 records, page 1/5"]),
    ("probe-timeout", 8, "no GSP_INIT_DONE in 10 s", 60,
     ["X1: no GSP_INIT_DONE in 10 s.", "LIBOS put: INIT=0 INTR=0 RM=0 MNOC=0 DBG=0 ROOT=0 RMON=0 KRNL=0",
      "LOGKRNL put 0, 0 qwords, 0 records, page 1/3", "(empty)"]),
    ("probe-errlog", 16, "other failure after B8 start", 80, ["event 1006", " errString: sim os error log"]),
    ("probe-stuck-exit", 21, None, 120, []),
    ("probe-stuck-b8", 22, None, 240, []),
]
PROBE_TOL_LO = 3                        # s, strict lower bound (early reset is a real bug)
PROBE_TOL_HI = 15                       # s, upper bound (< 20 s code spacing; absorbs TCG jitter on busy CI hosts)
# Never on the console after the marker (and never in the buffer: no hold, no B9, no BAR0 state dump).
PROBE_NEVER = ["Exit X1", "ResetSystem(EfiResetCold)", "Holding for capture", "B9 report", "HWCFG2", "MAILBOX0"]
# S7 probe: (name, BMB_FAULT, outcome or None, reset s, lines on the exit screen (the buffer's last 18), plain twin).
PROBE7_KEY = ["PROBE image: no console output from the B8 PROBE line to the cold reset.",
              "S7 seconds from the B8 PROBE line to the reset (picture lost, then POST):",
              "   40 GSP_INIT_DONE result nonzero    60 no GSP_INIT_DONE in 10 s",
              "   80 other failure in B8            100 unload ok, GSP halted, BM off",
              "  120 unload reply result nonzero    140 no unload reply in 10 s",
              "  160 other failure after INIT_DONE  180 watchdog: CPU stuck before exit",
              "  200-320 watchdog: CPU stuck in the exit screen (outcome + 160)"]
probe7_cases = [
    ("probe7-pass", 0, "unload ok, GSP halted, bus master off", 100,
     ["unload reply result 00000000", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000010 halted",
      "B10 ok: unload reply result 0, GSP suspended, RISC-V halted.", "B11 post-unload reads"] + B11_HALTED +
     ["CMDQ wptr 00000003 GSP rptr 00000003 STATQ wptr 00000005 CPU rptr 00000005",
      "PCI command after restore 0003", "X2: GSP halted, bus master off; freeing buffers."], "s7"),
    ("probe7-nonzero", 17, "GSP_INIT_DONE result nonzero", 40, ["LOGINIT put C8, 200 qwords, 50 records, page 5/5",
     "00C4 1AEA310 1AEA310 | 0204000000003F68 C0C4F76B24C0"], None),
    ("probe7-timeout", 8, "no GSP_INIT_DONE in 10 s", 60,
     ["X1: no GSP_INIT_DONE in 10 s.", "LIBOS put: INIT=0 INTR=0 RM=0 MNOC=0 DBG=0 ROOT=0 RMON=0 KRNL=0",
      "Log dump: 3 pages (KRNL 1 RM 1 INIT 1).", "LOGKRNL put 0, 0 qwords, 0 records, page 1/3", "(empty)"], None),
    ("probe7-errlog", 16, "other failure in B8", 80, ["event 1006", " errString: sim os error log"], None),
    ("probe7-unload-nz", 18, "unload reply result nonzero", 120,
     ["unload reply result 00000065", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000010 halted",
      "X1: unload did not complete."], "fault-18"),
    ("probe7-unload-to", 10, "no unload reply in 10 s", 140,
     ["B10: no unload reply in 10 s.", "MAILBOX0 80000000 suspended", "RISC-V CPUCTL 00000010 halted",
      "X1: unload did not complete."], "fault-10"),
    ("probe7-not-halted", 11, "other failure after GSP_INIT_DONE 0", 160,
     ["unload reply result 00000000", "MAILBOX0 80000000 suspended",
      "RISC-V CPUCTL 00000080 not halted after 4 s", "X1: unload did not complete."], "fault-11"),
    ("probe7-stuck-exit", 21, None, 260, [], None),
    ("probe7-stuck-b8", 22, None, 180, [], None),
    ("probe7-stuck-b10", 23, None, 180, [], None),
]
PROBE7_NEVER = ["Exit X1", "Exit X2", "ResetSystem(EfiResetCold)", "Holding for capture", "Returning EFI_SUCCESS",
                "hold 2 s each"]
for name, fault, *_ in probe_cases:
    cases.append((name, 6, f"-sim-probe-f{fault}", f"{SIM} -DBMB_PROBE=1 -DBMB_FAULT={fault}", "bmb.iso",
                  ["--edu", "--mark", PROBE_MARK, "--timeout", "330"], "probe", ""))
for name, fault, _, reset_s, _, _ in probe7_cases:
    cases.append((name, 7, f"-sim-probe-f{fault}", f"{SIM} -DBMB_PROBE=1 -DBMB_FAULT={fault}", "bmb.iso",
                  ["--edu", "--mark", PROBE_MARK, "--timeout", str(reset_s + 60)], "probe", ""))
if only:
    only += [c[5] for c in probe7_cases if c[0] in only and c[5]]
if fw == "570":
    cases = [c for c in cases if c[1] <= 4 and not c[0].startswith("fault")]


def trace_line(text):
    m = re.search(r"SIM: BAR0 from B8: (\d+) accesses, hash ([0-9A-F]{8})", text)
    return (int(m[1]), m[2]) if m else None


def probe_check(name, raw, qout):
    """BMB_PROBE case: returns the list of failed checks."""
    s7 = name.startswith("probe7-")
    if s7:
        _, fault, outcome, reset_s, lines, twin = next(c for c in probe7_cases if c[0] == name)
    else:
        _, fault, outcome, reset_s, lines = next(c for c in probe_cases if c[0] == name)
    bad = []
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", raw).replace("\r", "")
    bad += [f"key line missing: {k!r}" for k in (PROBE7_KEY if s7 else PROBE_KEY) if text.count(k) != 2]
    i = raw.find(PROBE_MARK)
    if i < 0:
        return bad + ["no B8 marker"]
    after = raw[raw.index("\n", i) + 1:]
    cls = after.find("\x1b[2J")        # the exit screen starts with ClearScreen
    silent = after if outcome is None else after[:cls]
    if outcome is not None and cls < 0:
        bad.append("no exit screen")
    if silent.strip():
        bad.append(f"console output between the marker and the exit screen: {silent[:120]!r}")
    m = re.search(r"mark->end ([0-9.]+) s", qout)
    if not m or not (reset_s - PROBE_TOL_LO <= float(m[1]) <= reset_s + PROBE_TOL_HI):
        bad.append(f"reset {m[1] if m else '?'} s after the marker, want [{reset_s - PROBE_TOL_LO}, {reset_s + PROBE_TOL_HI}]")
    if not qout.startswith("qemu-exit"):
        bad.append("guest did not reset")
    shown = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", after).replace("\r", "")
    never = PROBE7_NEVER if s7 else PROBE_NEVER
    if s7 and not twin:                 # init failed: no B9, no BAR0 state dump
        never = never + ["B9 report", "B10 unload", "HWCFG2", "MAILBOX0"]
    bad += [f"after the marker: {n!r}" for n in never if n in shown]
    if outcome is None:
        return bad
    h = re.search(r"PROBE exit: (.*); B8(?:-B10)? wait (\d+) ms; reset at B8\+(\d+) s", shown)
    if not h or h[1] != outcome or int(h[3]) != reset_s:
        bad.append(f"exit line {h[0] if h else None!r}, want {outcome!r} at B8+{reset_s}")
    q = re.search(r"SIM: BAR0 reads and writes while silent: (\d+)\n", shown)
    if not s7 and (not q or q[1] != "0"):
        bad.append("BAR0 access while silent")
    if s7:
        mine = trace_line(shown)
        want = (0, "00000000") if not twin else None
        if twin:
            tlog = Path(f"build/qemu/{fw}-{twin}.log")
            want = trace_line(re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", tlog.read_bytes().decode("latin-1"))) \
                if tlog.exists() else None
        if mine is None or mine != want:
            bad.append(f"BAR0 from B8 {mine}, want {want} (plain twin {twin})")
        if not q or not mine or int(q[1]) != mine[0]:
            bad.append(f"BAR0 while silent {q[1] if q else None} != BAR0 from B8 {mine}")
    f = re.search(r"PROBE buffer (\d+) B, (\d+) lines, (\d+) shown(?: \(the last\))?(, \d+ B dropped)?; reset in (\d+) ms\.",
                  shown)
    if not f or not h or int(f[5]) != reset_s * 1000 - int(h[2]):
        bad.append(f"summary {f[0] if f else None!r}: reset in must be {reset_s}000 - B8 wait")
    tail = after[after.index(f[0]) + len(f[0]):] if f else ""
    if tail.strip():
        bad.append(f"console output after the exit screen: {tail[:120]!r}")
    bad += [f"exit screen missing {l!r}" for l in lines if l not in shown]
    return bad

def log_check(name, raw, qout):
    """Plain S7 (RAM log) case: returns the list of failed checks."""
    _, defs, outcome, reset_s, replay, final, never = next(c for c in log_cases if c[0] == name)
    bad = []
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", raw).replace("\r", "")
    bad += [f"key line missing: {k!r}" for k in (LOG_KEY8 if name.startswith("s8") else LOG_KEY) if text.count(k) != 2]
    i = raw.find(LOG_MARK)
    if i < 0:
        return bad + ["no B8 LOG marker"]
    before = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", raw[:i]).replace("\r", "")
    after = re.sub(r"ps2_set_ledstate [^\n]*\n", "", raw[raw.index("\n", i) + 1:])   # --leds trace (heartbeat)
    cls = after.find("\x1b[2J")        # the replay starts with ClearScreen
    silent = after if outcome is None else after[:cls]
    if outcome is not None and cls < 0:
        bad.append("no replay")
    if silent.strip():
        bad.append(f"console output between the marker and the replay: {silent[:120]!r}")
    m = re.search(r"mark->end ([0-9.]+) s", qout)
    if not m or not (reset_s - PROBE_TOL_LO <= float(m[1]) <= reset_s + PROBE_TOL_HI):
        bad.append(f"reset {m[1] if m else '?'} s after the marker, want [{reset_s - PROBE_TOL_LO}, {reset_s + PROBE_TOL_HI}]")
    if not qout.startswith("qemu-exit"):
        bad.append("guest did not reset")
    shown = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", after).replace("\r", "")
    bad += [f"after the marker: {n!r}" for n in LOG_NEVER if n in shown]
    if outcome is None:
        return bad
    # Replay pages 1..N in order, each with its footer, then the final screen.
    pages = re.findall(r"RAM log from B8, page (\d+)/(\d+); reset at B8\+(\d+) s", shown)
    n = int(pages[0][1]) if pages else 0
    if [(int(a), int(b), int(c)) for a, b, c in pages] != [(k, n, reset_s) for k in range(1, n + 1)] or not n:
        bad.append(f"replay page headers {pages}")
    if shown.count("Any key: next page; else in ") != n:
        bad.append("one footer per replay page")
    x = shown.find("LOG exit: ")
    if x < 0:
        return bad + ["no final screen"]
    play, fin = shown[:x], shown[x:]
    h = re.match(r"LOG exit: (.*); wait (\d+) ms; reset B8\+(\d+) s\n", fin)
    if not h or h[1] != outcome or int(h[3]) != reset_s:
        bad.append(f"exit line {fin[:90]!r}, want {outcome!r} at B8+{reset_s}")
    f = re.search(r"RAM log (\d+) B, (\d+) lines, (\d+) pages, (\d+) B dropped\.\nCold reset in (\d+) s; "
                  r"any key resets now\.", fin)
    if not f or int(f[3]) != n:
        bad.append(f"summary {f[0] if f else None!r} (pages {n})")
    if f and fin[f.end():].strip():
        bad.append(f"console output after the final screen: {fin[f.end():][:120]!r}")
    if not trace_line(fin):
        bad.append("no BAR0 trace line on the final screen")
    bad += [f"replay missing {l!r}" for l in replay if l not in play and l not in before]
    bad += [f"final screen missing {l!r}" for l in final if l not in fin]
    bad += [f"replay missing final line {l!r}" for l in final if l not in play]
    bad += [f"after the marker: {l!r}" for l in never if l in shown]
    if name == "log-overflow" and f:
        # Head kept (first replay page as in fault-17), drop counted, kept + dropped = fault-17's bytes.
        full = Path(f"build/qemu/{fw}-fault-17.log")
        ft = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", full.read_bytes().decode("latin-1")).replace("\r", "") \
            if full.exists() else ""
        g = re.search(r"RAM log (\d+) B, (\d+) lines, (\d+) pages, (\d+) B dropped\.", ft)
        cut = re.search(r"\nRAM log full before B10: (\d+) B dropped\.\n", play)
        if not g or not cut or int(f[4]) != int(cut[1]) or int(f[4]) == 0 or g[4] != "0" \
                or int(f[1]) - len(cut[0]) + int(f[4]) != int(g[1]):
            bad.append(f"overflow arithmetic: kept {f[1]} dropped {f[4]} cut {cut[0] if cut else None!r} "
                       f"vs fault-17 {g[0] if g else None!r}")
        p1 = lambda t: t[t.find("page 1/"):t.find("Any key: next page")]
        if not ft or p1(play)[p1(play).find("\n"):] != p1(ft[ft.find(LOG_MARK):])[p1(ft[ft.find(LOG_MARK):]).find("\n"):]:
            bad.append("first replay page differs from fault-17's (head not kept)")
    return bad


Path("build/qemu").mkdir(parents=True, exist_ok=True)
selected = [c for c in cases if not only or c[0] in only]
build_lock = threading.Lock()
print_lock = threading.Lock()


def run_case(case):
    name, step, tag, defs, media, flags, want_exit, want_text = case
    out = f"build/bmb-{fw}-s{step}{tag}"
    target = f"{out}/{media}"
    mk = ["make", "-s", "TARGET=nvidia-gb20x", f"BMB_FW={fw}", f"BMB_STEP={step}", f"BMB_TAG={tag}"]
    if synth:
        use_defs = (defs + " -DBMB_SIM_BLOBS").strip() if "-DBMB_SIM" in defs else defs
        mk += [f"BMB_DEFS={use_defs}", "BMB_MEDIA=build/bmb-media-sim"]
        if "-DBMB_SIM" in defs:
            mk += ["BMB_PINS_DIR=build/bmb-fw-sim"]
    else:
        mk += [f"BMB_DEFS={defs}"]
    mk.append(target)
    with build_lock:
        r = subprocess.run(mk, capture_output=True, text=True)
    if r.returncode:
        res = (name, False, "build failed: " + r.stderr[-300:])
        with print_lock:
            print("FAIL " + name + ": " + res[2], flush=True)
        return res
    log = f"build/qemu/{fw}-{name}.log"
    env = dict(os.environ)
    env["TMPDIR"] = str(Path("build").resolve())
    q = subprocess.run([sys.executable, "tests/bmb_qemu.py", target, log, "--timeout", "300", *flags],
                       capture_output=True, text=True, env=env)
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "\n", Path(log).read_bytes().decode("latin-1")).replace("\r", "")
    exits = re.findall(r"Exit (X[012])", text)
    if want_exit in ("probe", "log"):
        check = probe_check if want_exit == "probe" else log_check
        missing = check(name, Path(log).read_bytes().decode("latin-1"), q.stdout)
        ok = not missing
        res = (name, ok, q.stdout.strip() + (f" MISSED {missing}" if missing else ""))
        with print_lock:
            print(("PASS " if ok else "FAIL ") + name + ": " + res[2], flush=True)
        if tag != "-sim":
            shutil.rmtree(out, ignore_errors=True)
        return res
    ok = exits == [want_exit] and want_text in text
    must, never = extra.get(name, ([], []))
    missing = [m for m in must if m not in text] + [f"not {n}" for n in never if n in text]
    ok &= not missing
    if want_exit == "X1":
        ok &= "ResetSystem(EfiResetCold)" in text and q.stdout.startswith("qemu-exit")
    else:
        ok &= "Returning EFI_SUCCESS" in text
    note = ""
    if "--iommu" in flags:  # reported, not asserted: OVMF leaves DMA remapping off
        note = f", vtd_dmar_enable events={text.count('vtd_dmar_enable')}"
    if must or never:
        note += f", extra {len(must)}+{len(never)}" + (f" MISSED {missing}" if missing else "")
    res = (name, ok, f"{q.stdout.strip()} want {want_exit} + '{want_text}'{note}")
    with print_lock:
        print(("PASS " if ok else "FAIL ") + name + ": " + res[2], flush=True)
    if tag.startswith("-sim-f"):
        shutil.rmtree(out, ignore_errors=True)
    return res


if jobs > 1:
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(run_case, selected))
else:
    results = [run_case(c) for c in selected]
fails = [r for r in results if not r[1]]
print(f"{'PASS' if not fails else 'FAIL'}: {len(results)} cases, {len(fails)} failures (fw {fw})")
sys.exit(1 if fails else 0)
