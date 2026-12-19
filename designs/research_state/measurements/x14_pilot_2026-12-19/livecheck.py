"""Print nice, CPU affinity and the allocator setting of every live process of one run (name from $X14P_RUN)."""
import os
name = os.environ["X14P_RUN"]
me = os.getpid()
for d in sorted(os.listdir("/proc"), key=lambda x: int(x) if x.isdigit() else -1):
    if not d.isdigit() or int(d) == me:
        continue
    try:
        cmd = open(f"/proc/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        if name not in cmd:
            continue
        env = open(f"/proc/{d}/environ", "rb").read().split(b"\0")
        alloc = [e.decode() for e in env if e.startswith(b"PYTORCH_CUDA_ALLOC_CONF=")]
        stat = open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()
        aff = sorted(os.sched_getaffinity(int(d)))
        nthreads = len(os.listdir(f"/proc/{d}/task"))
        print(f"pid {d} nice {stat[16]} threads {nthreads} affinity {aff} alloc {alloc} cmd {cmd[:150]}")
    except (OSError, IndexError):
        pass
