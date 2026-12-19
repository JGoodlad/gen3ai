import json, sys, glob, os, statistics
root = sys.argv[1]
for d in sorted(glob.glob(os.path.join(root, "p*_r*"))):
    cell = os.path.basename(d)
    f = os.path.join(d, cell + ".json")
    if not os.path.exists(f):
        print(cell, "no result"); continue
    r = json.load(open(f))
    t = [x for x in r.get("rollouts", []) if x.get("timed")]
    if not t:
        print(cell, r.get("status"), (r.get("error") or "")[:300]); continue
    e = [x["env_steps_per_s"] for x in t]; g = [x["gpu_wait_ms_per_host_step"] for x in t]
    c = [x["core_ms_per_host_step"] for x in t]
    print(f"{cell}: status {r.get('status')} n {len(t)} env steps/s median {statistics.median(e):.0f} "
          f"[{min(e):.0f}, {max(e):.0f}] gpu_wait ms/host step median {statistics.median(g):.2f} [{min(g):.2f}, {max(g):.2f}] "
          f"core {statistics.median(c):.2f} host steps {statistics.median([x['host_steps'] for x in t]):.0f} "
          f"p2 share {statistics.median([x['p2_policy_share'] for x in t]):.3f} peak MiB {t[-1].get('peak_reserved_mib')} "
          f"started {r.get('started')} finished {r.get('finished')}")
