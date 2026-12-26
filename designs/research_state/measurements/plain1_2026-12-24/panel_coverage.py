"""PLAIN-1 Amendment 1: how far the U panels leave our own team files: species, moves and species-and-move pairs the panels hold and
data/teams/{sample,others} never does. PYTHONPATH=src python panel_coverage.py > panel_coverage.log"""
import re,collections
from pathlib import Path
from main import heldout_panels as HP
from utils.paths import repo_path
def parse(txt):
    out=[]; cur=None
    for ln in txt.splitlines():
        ln=ln.strip()
        if not ln: cur=None; continue
        if cur is None and not ln.startswith("-") and ":" not in ln.split("@")[0]:
            n=ln.split("@")[0].strip(); m=re.findall(r"\(([^)]+)\)",n); m=[x for x in m if x not in("M","F")]
            cur={"s":(m[-1] if m else re.sub(r"\s*\((M|F)\)","",n)).strip().lower(),"m":[]}; out.append(cur)
        elif ln.startswith("-") and cur is not None: cur["m"].append(re.sub(r"\[.*","hidden power" if "Hidden" in ln else "",ln[1:].strip()).split(" [")[0].lower().replace("hidden power hidden power","hidden power"))
    return out
pool=[parse(p.read_text()) for d in ("sample","others") for p in repo_path(f"data/teams/{d}").rglob("*.txt")]
pool=[t for t in pool if t]; print("pool files",len(pool), "sizes", collections.Counter(map(len,pool)))
S=collections.Counter(m["s"] for t in pool for m in t); M=collections.Counter(x for t in pool for m in t for x in m["m"])
P=collections.Counter((m["s"],x) for t in pool for m in t for x in m["m"])
print("pool species",len(S),"moves",len(M))
for name in ("home72","forum72","heldout72_hpfix","p72"):
    T=[parse(max(t,key=len)) for t in HP.panel_team_texts(name)]
    mons=[m for t in T for m in t]
    print(name,len(T),"teams;", "with a species the pool never has", sum(any(m["s"] not in S for m in t) for t in T), "| with a move the pool never has", sum(any(x not in M for m in t for x in m["m"]) for t in T),
      "| species in <1% of pool teams", sum(any(S[m["s"]]<0.01*len(pool) for m in t) for t in T), "| mons unseen %.1f%%"%(100*sum(m["s"] not in S for m in mons)/len(mons)), "| (species,move) pairs unseen %.1f%%"%(100*sum(P[(m["s"],x)]==0 for m in mons for x in m["m"])/sum(len(m["m"]) for m in mons)))
