"""The side pin against the read pin: what differs, by git and by the play path. A frozen record (PREREG §3):
    python designs/research_state/measurements/wide_reads_2026-12-25/side_pin_proof.py > .../side_pin_proof.log
Run from any checkout that holds both commits; the play path is computed by THAT checkout's `main.reads.playpath`
(the log holds one run from the side-pin checkout, the pin's own code, and one from the registering branch)."""
import subprocess
import sys

import main.reads.playpath as PP

PIN = "15136b61634b667bb9da5ccc6647ff9265238829"
SIDE = "f1e7aa16fbc8f6f399e484516c69e1a325a0c009"


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout


print(f"playpath code: {PP.__file__}")
print(f"side pin {SIDE}: parents {git('rev-list', '--parents', '-n', '1', SIDE).split()[1:]} (one parent: the read pin)")
names = git("diff", "--name-status", PIN, SIDE).splitlines()
teams = [n for n in names if "/teams_wide72/" in n or "/teams_nonwide72/" in n]
print(f"git diff {PIN[:9]}..{SIDE[:9]}: {len(names)} files; {len(teams)} are the two panels' team files (all added: "
      f"{all(n.startswith('A') for n in teams)}); the rest:")
for n in names:
    if n not in teams:
        print("   " + n)
num = git("diff", "--numstat", PIN, SIDE, "--", "src/main/x35/kakuna.py").split()
print(f"src/main/x35/kakuna.py: {num[0]} lines added, {num[1]} removed; the added lines:")
for ln in git("diff", "-U0", PIN, SIDE, "--", "src/main/x35/kakuna.py").splitlines():
    if ln.startswith("+") and not ln.startswith("+++"):
        print("   " + ln)
a, b = PP.play_files(PIN), PP.play_files(SIDE)
d = PP.differences(a, b)
print(f"play path at the read pin: {len(a)} files, digest {PP.digest(a)}")
print(f"play path at the side pin: {len(b)} files, digest {PP.digest(b)}")
print(f"play-path files that differ: {len(d)}")
for x in d:
    print("   " + x)
sys.exit(0 if sorted(d) == ["changed designs/research_state/heldout_panels.json", "changed src/main/x35/kakuna.py"]
         else 1)
