#!/usr/bin/env python3
"""
Collective-level P2P validation — the tier below `nvidia-smi topo -p2p` and copy benchmarks.

WHY THIS EXISTS
  A driver reporting `topo -p2p = OK`, a passing `p2pBandwidthLatencyTest`, and a successful
  `cuMemSetAccess` do NOT prove NCCL works. All three were true, on the same rig, while every
  collective deadlocked — and one NCCL setting made them return wrong data instead.

  The reason is structural: a copy benchmark *synchronizes after* the transfer, so it can ride
  completion-time flushing. NCCL's producer and consumer kernels stay resident and must observe
  each other's writes while both are still running. Any copy-then-sync test passes on a mapping
  where NCCL cannot work.

WHAT IT DOES
  Runs the same tiny all-reduce twice:
    ARM A — P2P on, wherever the driver allows it (NCCL_P2P_LEVEL=SYS)
    ARM B — NCCL_P2P_DISABLE=1 (host-staged control; should ALWAYS pass)
  Small (4 B) and large (16 MiB) payloads, because NCCL selects different protocols by size
  (LL vs Simple) and they can fail differently.

  With two cards that is one all-reduce between them. With more, every pair is checked and then all
  cards together, so one bad link can't hide behind the good ones.

  Rank r contributes r + 1 (two cards: 1.0 and 2.0, so every element must return exactly 3.0).
  Correctness is checked, not merely completion — a collective that finishes with the wrong answer
  is worse than one that hangs, and that failure mode is real (NCCL_P2P_USE_CUDA_MEMCPY=1 produced
  it). EVERY card's result counts: a one-way fault leaves the first card's copy correct.
  One timeout covers a whole arm, so the pairs after a hang read "not reached".

  Arm A sets NCCL_P2P_LEVEL=SYS. Left alone, NCCL uses P2P between PCIe slots only on an AMD
  machine with at most two cards; anywhere else it would stage through host memory and this check
  would pass without testing P2P at all. The result says which path was really used. An engine may
  use P2P between fewer of the cards than this does: scripts/detect_nvlink.sh picks its level.

  Arm B is what makes the result trustworthy: if the control also fails, the verdict is
  INCONCLUSIVE rather than a false P2P accusation.

SAFETY
  Read-only. ~16 MiB per GPU. Changes no configuration, writes no files. Each arm runs in its own
  process group under a hard timeout, so a hang is killed rather than left wedging the machine.

USAGE
  python3 p2p_collective_check.py            # every card, every pair
  GPUS=0,3 TIMEOUT_S=120 python3 p2p_collective_check.py

  Normally invoked via scripts/p2p-validate.sh, which runs it inside a container that has torch.

EXIT CODES
  0 healthy · 2 collectives hang · 3 collectives return wrong data · 5 unusable
  4 inconclusive: the control failed too, or the cards never used P2P
"""

import os
import re
import time
import signal
import subprocess
import sys

TIMEOUT_S = int(os.environ.get("TIMEOUT_S") or 0)      # 0 = main() picks one for this many cards
GPUS = os.environ.get("GPUS", "")              # empty = every card nvidia-smi lists (main() fills it in)
BASE_PORT = int(os.environ.get("BASE_PORT", "29517"))
SIZES = [("4 B    (small -> LL proto)", 1), ("16 MiB (large -> Simple proto)", 4 * 1024 * 1024)]

EXIT_HEALTHY, EXIT_HANG, EXIT_WRONG, EXIT_INCONCLUSIVE, EXIT_UNUSABLE = 0, 2, 3, 4, 5


def gpu_ids():
    return [g.strip() for g in GPUS.split(",") if g.strip()]


def rank_groups(n):
    """The ranks that all-reduce together: every pair, then all cards at once."""
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return pairs if n == 2 else pairs + [tuple(range(n))]


def child_env(**extra):
    """The environment of every child: the asked-for cards, numbered the way nvidia-smi numbers them."""
    env = dict(os.environ, GPUS=GPUS, CUDA_VISIBLE_DEVICES=GPUS, CUDA_DEVICE_ORDER="PCI_BUS_ID")
    env.update(extra)
    return env


# ----------------------------------------------------------------- worker side
def _worker(rank, world, port):
    import ctypes
    import torch
    import torch.distributed as dist

    # NCCL logs through C's stdout, which holds lines back when it is a pipe. Write each one at once
    # (1 = _IOLBF), or read_arm() would credit a pair's connection to a later pair, or lose it in a hang.
    # Without it only the "card to card" labels suffer, so never fail on it.
    try:
        libc = ctypes.CDLL(None)
        libc.setvbuf(ctypes.c_void_p.in_dll(libc, "stdout"), None, 1, 0)
    except (OSError, ValueError, AttributeError):
        pass
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    torch.cuda.set_device(rank)

    # Every rank creates every group, in the same order: torch requires it.
    groups = [(g, None if len(g) == world else dist.new_group(list(g))) for g in rank_groups(world)]
    ok = True
    for gi, (ranks, comm) in enumerate(groups):
        if rank not in ranks:
            continue
        print(f"P2PCHECK START {gi} {rank} {os.getpid()}", flush=True)
        expected = float(sum(r + 1 for r in ranks))
        for si, (_, n) in enumerate(SIZES):
            t = torch.full((n,), float(rank + 1), device=f"cuda:{rank}", dtype=torch.float32)
            dist.all_reduce(t, group=comm)
            torch.cuda.synchronize()
            wrong = int((t != expected).sum().item())
            got = t[t != expected][0].item() if wrong else expected
            print(f"P2PCHECK RESULT {gi} {rank} {si} {expected} {got} {wrong}", flush=True)
            ok = ok and wrong == 0

    dist.barrier()
    dist.destroy_process_group()
    sys.exit(0 if ok else 2)


def _run_worker():
    import torch.multiprocessing as mp
    n = len(gpu_ids())
    mp.spawn(_worker, args=(n, int(os.environ["P2PCHECK_PORT"])), nprocs=n, join=True)


# ----------------------------------------------------------------- driver side
def read_arm(out, ids, timed_out):
    """One arm's raw output -> (PASS | WRONG | HANG | ERROR, lines to print, {group: went card to card?}).
    Pure, so the test can feed it the failures a healthy rig never produces."""
    started, results, group_of, paths = {}, {}, {}, {}
    for line in out.splitlines():
        if m := re.search(r"P2PCHECK START (\d+) (\d+) (\d+)", line):
            started.setdefault(int(m[1]), set()).add(int(m[2]))
            group_of[m[3]] = int(m[1])
        elif m := re.search(r"P2PCHECK RESULT (\d+) (\d+) (\d+) (\S+) (\S+) (\d+)", line):
            results[int(m[1]), int(m[2]), int(m[3])] = (m[4], m[5], int(m[6]))
        # NCCL's own log says how it connected two cards ("host:pid:tid [0] NCCL INFO Channel … via P2P/CUMEM").
        # It connects a group at its first all-reduce, so the line belongs to the group that process is in.
        elif (m := re.search(r":(\d+):\d+ \[\d+\] NCCL INFO .*\bvia (P2P|SHM|NET)\b", line)) and m[1] in group_of:
            paths.setdefault(group_of[m[1]], set()).add(m[2])
    groups, lines, states = rank_groups(len(ids)), [], []
    direct = {",".join(ids[r] for r in groups[gi]): p == {"P2P"} for gi, p in sorted(paths.items())}
    for gi, ranks in enumerate(groups):
        name = ",".join(ids[r] for r in ranks)
        cells = [(r, si) for si in range(len(SIZES)) for r in ranks]
        bad = [(r, si) for r, si in cells if results.get((gi, r, si), ("", "", 0))[2]]
        if bad:
            state = "WRONG"
        elif all((gi, r, si) in results for r, si in cells):
            state = "PASS"
        elif started.get(gi) == set(ranks):                        # all its cards were in it. A card that only
            state = "HANG" if timed_out else "ERROR"               # waits for one stuck elsewhere proves nothing
        else:
            state = "NOT RUN"
        states.append(state)
        if len(groups) == 1:                                       # two cards: a line per size
            for si, (label, n) in enumerate(SIZES):
                got = [results.get((gi, r, si)) for r in ranks]
                if None in got:
                    continue
                shown = next((g for g in got if g[2]), got[0])
                cards = ",".join(ids[r] for r, g in zip(ranks, got) if g[2])
                word = f"WRONG on GPU {cards} ({shown[2]}/{n} elements)" if cards else "OK"
                lines.append(f"    {label:<34} expect {shown[0]}  got {shown[1]}  -> {word}")
            if name in direct:
                lines.append("    path: " + ("card to card" if direct[name] else "through host memory"))
        else:
            word = {"PASS": "OK", "HANG": "HUNG", "ERROR": "FAILED (no result)",
                    "NOT RUN": "not reached"}.get(state, state)
            if bad:
                word += " on GPU " + ",".join(dict.fromkeys(ids[r] for r, _ in bad))
            if name in direct:
                word += ", " + ("card to card" if direct[name] else "through host memory")
            lines.append(f"    GPUs {name:<{len(','.join(ids))}}   {word}")
    if "WRONG" in states:
        status = "WRONG"
    elif timed_out:
        status = "HANG"
    else:
        status = "PASS" if all(s == "PASS" for s in states) else "ERROR"
    return status, lines, direct


def _arm(name, extra_env, port):
    """Run one arm in its own process group. Returns read_arm()'s status and paths."""
    env = child_env(P2PCHECK_WORKER="1", P2PCHECK_PORT=str(port),     # distinct per arm: a killed arm can hold its port
                    NCCL_DEBUG="INFO", **extra_env)

    print(f"\n  {name}")
    proc = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", start_new_session=True,
    )
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        # kill the whole group — mp.spawn children outlive a bare proc.kill()
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        out, _ = proc.communicate()

    status, lines, direct = read_arm(out, gpu_ids(), timed_out)
    for line in lines:
        print(line)
    if timed_out:
        print(f"    HUNG — no result in {TIMEOUT_S}s (killed)")
    if status == "ERROR":
        errors = [ln.strip()[:150] for ln in out.splitlines() if "error" in ln.lower() and "NCCL INFO" not in ln]
        print("\n".join(f"    {ln}" for ln in errors[-6:]) or "    (no error text)")
        print(f"    (arm did not report every result; exit={proc.returncode})")
    return status, direct


def verdict(a, b, staged=()):
    """Pure verdict logic → (message, exit_code). `staged`: the groups of cards whose arm-A
    traffic went through host memory. Kept separate and side-effect free because every
    FAILURE branch is unreachable on a healthy rig — the only way to verify them is a
    test. See scripts/tests/test-p2p-validate.sh."""
    if b != "PASS":
        return ("  INCONCLUSIVE — the P2P-off control also failed, so something unrelated is\n"
                "  wrong (install / driver / GPU visibility). This is NOT a P2P finding.",
                EXIT_INCONCLUSIVE)
    if a == "PASS" and staged:
        return (f"  P2P NOT IN USE between GPUs {' and '.join(staged)}.\n"
                "  The results are right, but the data went through host memory, so this says nothing\n"
                "  about P2P. Usual cause: the driver doesn't allow it (`nvidia-smi topo -p2p r` must\n"
                "  show OK between the cards; docs/PCIE_P2P.md), or NCCL_P2P_DISABLE is set.",
                EXIT_INCONCLUSIVE)
    if a == "PASS":
        return ("  HEALTHY — collectives complete correctly with P2P on.",
                EXIT_HEALTHY)
    if a == "HANG":
        return ("  *** BUG — collectives HANG with P2P on, but pass with it off. ***\n"
                "  Workaround: NCCL_P2P_DISABLE=1 (or NCCL_P2P_LEVEL=PXB), or NVLINK_MODE=force_off.",
                EXIT_HANG)
    if a == "WRONG":
        return ("  *** SERIOUS — collectives COMPLETE WITH WRONG DATA with P2P on. ***\n"
                "  Silent corruption. Set NCCL_P2P_DISABLE=1 now and treat any multi-GPU output\n"
                "  from this rig as suspect until it is resolved.",
                EXIT_WRONG)
    return (f"  ARM A errored ({a}) — see output above.", EXIT_INCONCLUSIVE)



def peer_bandwidth(gpu_a=0, gpu_b=1, mib=256, reps=5, warm_s=0.5):
    """Peer vs host-staged D2D bandwidth — a SIZING aid, never a health signal.

    ⚠️ This deliberately sits BELOW the verdict and cannot change it. A rig can hit
    full peer bandwidth and still return WRONG DATA from collectives — juslex
    measured exactly that (club-3090#922: 6.60 GB/s peer, bytes verified, and every
    request came back garbage). The whole premise of this script is that copy-based
    tests cannot validate NCCL, so a number produced here must never read as a pass.

    What it IS good for: deciding whether enabling P2P is worth the DKMS burden on
    YOUR hardware, and checking our "~30% of NVLink's prefill premium" claim locally
    instead of taking it on faith.

    Both GPUs are woken with `warm_s` of host traffic before anything is timed (#1507). A
    peer copy only raises the SOURCE GPU's P-state: the destination stays in P8 with its
    link at Gen1 and caps the copy at ~2-3 GB/s however long it runs (2x 3090 x8/x8 Gen4:
    3.2 GB/s cold vs 13.1 GB/s once both are awake). Real TP inference keeps both GPUs
    busy, so the woken number is the one that matters.
    """
    try:
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            return None
        n = mib * 1024 * 1024 // 4
        src = torch.empty(n, dtype=torch.float32, device=f"cuda:{gpu_a}")
        dst = torch.empty(n, dtype=torch.float32, device=f"cuda:{gpu_b}")
        host = torch.empty(n, dtype=torch.float32, device="cpu", pin_memory=True)
        nbytes = src.numel() * src.element_size()

        def sync():                                               # a copy spans both devices;
            for dev in (gpu_a, gpu_b):                            # bare synchronize() waits on one
                torch.cuda.synchronize(dev)

        def wake():                                               # see docstring: lift BOTH GPUs
            t_end = time.perf_counter() + warm_s                  # out of P8 / Gen1 first
            while time.perf_counter() < t_end:
                src.copy_(host); dst.copy_(host); sync()

        def timed(fn_):
            fn_(); sync()                                         # warm, excluded
            best = 0.0
            for _ in range(reps):
                t0 = time.perf_counter(); fn_(); sync()
                gbs = nbytes / (time.perf_counter() - t0) / 1e9
                best = max(best, gbs)                             # best-of, not mean:
            return best                                           # noise here is one-sided

        wake()
        direct = timed(lambda: dst.copy_(src))
        staged = timed(lambda: (host.copy_(src), dst.copy_(host)))
        return direct, staged
    except Exception:
        return None                                               # never break the verdict


def _bandwidth_on_pairs():
    """peer_bandwidth() on each pair of the GPUS cards: a child process under the SAME
    CUDA_VISIBLE_DEVICES=GPUS mask the arms use, so its cuda:0 / cuda:1 are the cards
    the user asked for. Called in this process instead, the probe always measured
    physical GPU0<->GPU1 whatever --gpus said (#1620). The child also puts the copy
    under TIMEOUT_S like the arms. Returns [("0,1", direct, staged), ...]."""
    ids = gpu_ids()
    names = [",".join(ids[r] for r in g) for g in rank_groups(len(ids)) if len(g) == 2]
    try:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__)],
            env=child_env(P2PCHECK_BW="1"), capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT_S,
        )
    except (subprocess.TimeoutExpired, OSError):
        return []
    rows = []
    for name, line in zip(names, (ln for ln in proc.stdout.splitlines() if ln.startswith("BW="))):
        try:
            direct, staged = (float(v) for v in line[3:].split(","))
        except ValueError:
            continue
        rows.append((name, direct, staged))
    return rows


def _bandwidth_child():
    for ranks in rank_groups(len(gpu_ids())):
        if len(ranks) == 2:
            bw = peer_bandwidth(*ranks)
            print("BW=%.6f,%.6f" % bw if bw else "BW=-", flush=True)


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def main():
    bar = "=" * 76
    print(bar); print("  P2P COLLECTIVE CHECK"); print(bar)

    gpus = _sh(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"])
    if not gpus:
        print("\n  ERROR: nvidia-smi unavailable.")
        return EXIT_UNUSABLE
    print("\n  " + "\n  ".join(gpus.splitlines()[:8]))
    if len(gpus.splitlines()) < 2:
        print("\n  Only one GPU visible — a collective needs two. Nothing to check.")
        return EXIT_UNUSABLE
    listed = [ln.split(",")[0].strip() for ln in gpus.splitlines()]
    global GPUS
    GPUS = ",".join(gpu_ids() or listed)
    ids = gpu_ids()
    missing = [g for g in ids if g.isdigit() and g not in listed]
    if missing or len(ids) < 2 or len(set(ids)) != len(ids):
        print(f"\n  ERROR: --gpus {GPUS}: name two or more different cards from the list above.")
        return EXIT_UNUSABLE
    global TIMEOUT_S
    TIMEOUT_S = TIMEOUT_S or max(90, 10 * len(rank_groups(len(ids))))
    print(f"\n  checking GPUs {GPUS}" + ("" if len(ids) == 2 else ": every pair, then all together"))

    topo = _sh(["nvidia-smi", "topo", "-p2p", "r"])
    if topo:
        print("\n  topo -p2p r:")
        print("  " + "\n  ".join(ln for ln in topo.splitlines()[:len(listed) + 1] if ln.strip()))
    lic = _sh(["modinfo", "-F", "license", "nvidia"])
    if lic:
        flavour = "OPEN — P2P-capable" if "MIT" in lic else "proprietary — refuses P2P on GeForce"
        print(f"\n  driver module license: {lic}   ({flavour})")

    a, direct = _arm("ARM A — P2P on, wherever the driver allows it (NCCL_P2P_LEVEL=SYS)", {"NCCL_P2P_LEVEL": "SYS"}, BASE_PORT)
    b, _ = _arm("ARM B — P2P off (NCCL_P2P_DISABLE=1, the control)", {"NCCL_P2P_DISABLE": "1"}, BASE_PORT + 1)

    print("\n" + bar)
    print(f"  ARM A (P2P on)           : {a}")
    print(f"  ARM B (P2P off, control) : {b}")
    print(bar)

    msg, rc = verdict(a, b, [name for name, p2p in direct.items() if not p2p])
    print(msg)
    if rc == EXIT_HEALTHY:
        silent = [name for name in (",".join(ids[r] for r in g) for g in rank_groups(len(ids))) if name not in direct]
        if silent:
            print(f"  NCCL's log doesn't say how it connected GPUs {' and '.join(silent)}: `nvidia-smi topo -p2p r`")
            print("  must show OK between them, or this didn't test P2P.")
        else:
            print("  An engine may use P2P between fewer of the cards; its `[nvlink]` startup lines say.")
    print(bar)
    if rc in (EXIT_HANG, EXIT_WRONG):
        print("\n  Why the usual checks miss this: a copy benchmark synchronizes AFTER the")
        print("  transfer, so it can ride completion-time flushing. NCCL's producer and consumer")
        print("  kernels stay resident and must observe each other's writes mid-flight. Any")
        print("  copy-then-sync test therefore passes on a mapping where NCCL cannot work.")
    rows = _bandwidth_on_pairs()
    if rows:
        print()
        two = len(ids) == 2
        if not two:
            print("  bandwidth (256 MiB D2D, both woken, best of 5):")
        ratios = {}
        for name, direct_gbs, staged_gbs in rows:
            ratios[name] = ratio = direct_gbs / staged_gbs if staged_gbs > 0 else 0
            print((f"  bandwidth, GPUs {name} (256 MiB D2D, both woken, best of 5) : " if two else f"    GPUs {name:<5}   ")
                  + f"peer {direct_gbs:.2f} GB/s   host-staged {staged_gbs:.2f} GB/s   ({ratio:.2f}x)")
        slow = [name for name, ratio in ratios.items() if ratio < 1.05]
        if slow:
            where = "" if two else f" on GPUs {' and '.join(slow)}"
            print(f"    → NO peer advantage measured{where} — transfers are not taking the peer path")
        elif min(ratios.values()) >= 1.5:
            print("    → the peer path is materially faster here; P2P is worth having")
        else:
            print("    → modest gain; weigh it against rebuilding a DKMS module every driver bump")
        print("    ⚠️ THROUGHPUT IS NOT A CORRECTNESS SIGNAL. A rig can reach full peer bandwidth")
        print("       and still return wrong data (#922). The VERDICT above is the only health")
        print("       claim on this page; this number only tells you whether it is worth enabling.")
    print()
    return rc


if __name__ == "__main__":
    if os.environ.get("P2PCHECK_WORKER"):
        _run_worker()
    elif os.environ.get("P2PCHECK_BW"):
        _bandwidth_child()
    else:
        sys.exit(main())
