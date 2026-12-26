"""Two checks of the reads' SIDE PIN, run with the side pin's own code and its own Rust build. No game, no battle.

A frozen record of the wide reads' registration (PREREG §3). Run from the clean read checkout, by path:

    cd /home/goodlad/dev/gen3ai-reads/wide_reads_f1e7aa16 && export PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES=""
    python <main>/designs/research_state/measurements/wide_reads_2026-12-25/pin_checks.py coverage
    python <main>/designs/research_state/measurements/wide_reads_2026-12-25/pin_checks.py load <read spec>...

`coverage`: can THIS commit play every team of `wide72` and `nonwide72`? The panels were validated against the
branch tip's engine, not the pin's. For each panel's 72 committed team files:
  1. the pinned validator (`ladder_corpus_filter.js`, through `utils.team_corpora.build_w_forum.showdown_rows`)
     accepts the team and names its species, moves, items and abilities;
  2. the engine's coverage oracle `scan_move_probe` (this checkout's build, `utils.ladder_corpus.build.engine_verdicts`)
     answers `ran` for every one of those ids;
  3. the data facade resolves every id (`agents.gen3_data.{species,moves,items,abilities}.get`): the observation's
     mappings are assembled from these dexes;
  4. OUR side's pack: `main.anchors.session.build_team_source` over the directory keeps all 72, Showdown's validator
     accepts each pack, and the validator's re-pack (what the front end plays) plays the same set as our pack
     (`showdown_packs`' `legacy_diffs` empty): the pin's own `our_side_played_team_integration_test`, on these dirs;
  5. Kakuna's side reads the same bytes (`<id>.gen3ou_team` is a byte copy) and packs them through Showdown, refusing
     at startup unless `pack_oracle.js` agrees (`peer_scripts/team_pack.build`): the same two calls, `showdown_packs`
     then `oracle_defects`, over each paste. Not covered: whether Metamon's LEGACY packer played a file differently
     (`peer_pack_changed`, a regime stamp that only the peer's own environment computes, at the first unit).
Exit 1 names every team and id that fails; the registered panels are never changed for it.

`load`: how does this commit load each file a spec names? `main.anchors.core_side.load_policy(path, "cpu", "auto")`
is the play tool's loader; it records `model_loader` (bare / foreign), which enters the regime id, and `policy_mode`
(eval / train / mixed), which enters it unless `train`. One anchor group must hold ONE value of each, so the check
prints both per file and exits 1 if a spec's group would span two.
"""
import hashlib
import json
import sys
from pathlib import Path

PANELS = ("wide72", "nonwide72")
KINDS = (("species", "species"), ("move", "moves"), ("item", "items"), ("ability", "abilities"))


def coverage() -> int:
    import main.x35.kakuna as KA
    from agents import gen3_data
    from main import heldout_panels as HP
    from main.anchors.peer_scripts.team_pack import oracle_defects, showdown_packs
    from main.anchors.session import build_team_source, load_team_texts, team_set_digest
    from utils.bridge.sim_bridge_bin import resolve_scan_move_probe_bin
    from utils.bridge.team_validator import validate_teams_locally
    from utils.ladder_corpus.build import engine_verdicts
    from utils.paths import repo_path, src_path
    from utils.team_corpora.build_w_forum import showdown_rows

    bridge = str(src_path("utils", "bridge"))
    facade = {"species": gen3_data.species, "move": gen3_data.moves, "item": gen3_data.items,
              "ability": gen3_data.abilities}
    print(f"code: {KA.__file__}")
    print(f"scan_move_probe: {resolve_scan_move_probe_bin()}")
    bad = 0
    for panel in PANELS:
        ent = HP.panel_entry(panel)
        d = repo_path(ent["team_dir"])
        texts = dict(HP.panel_team_texts(panel))
        print(f"\n{panel}: {len(texts)} committed team files in {ent['team_dir']}; the pin's content digest "
              f"{team_set_digest(d)} (registry {ent['content_digest']}); loader count {len(load_team_texts(d))}")
        rows = showdown_rows({Path(lab).stem: t.strip() for lab, t in texts.items()})
        not_ok = sorted(i for i, r in rows.items() if r["verdict"] != "ok")
        print(f"  1. pinned validator: {len(rows) - len(not_ok)} of {len(rows)} ok")
        for i in not_ok:
            bad += 1
            print(f"     FAIL {i}: {rows[i]['verdict']}: {str(rows[i].get('why', ''))[:200]}")
        verdicts = engine_verdicts(list(rows.values()))
        for kind, key in KINDS:
            ids = sorted({i for r in rows.values() if r["verdict"] == "ok" for i in r[key]})
            no_run = sorted(i for i in ids if verdicts[kind].get(i) != "ran")
            unknown = sorted(i for i in ids if i and facade[kind].get(i) is None)
            print(f"  2. engine oracle, {kind}: {len(ids) - len(no_run)} of {len(ids)} ids `ran`"
                  f" | 3. data facade: {len(ids) - len(unknown)} of {len(ids)} resolve")
            for i in no_run:
                bad += 1
                holders = sorted(t for t, r in rows.items() if i in r.get(key, ()))
                print(f"     FAIL engine {kind} {i}: {verdicts[kind].get(i)}; teams {holders}")
            for i in unknown:
                bad += 1
                holders = sorted(t for t, r in rows.items() if i in r.get(key, ()))
                print(f"     FAIL facade {kind} {i}: unknown; teams {holders}")
        packs = list(build_team_source({"kind": "dir", "path": str(d)}, 1, []).packed_teams)
        vs = validate_teams_locally("gen3ou", packs)
        refused = [i for i, v in enumerate(vs) if not (v["valid"] and v.get("packed"))]
        srows = showdown_packs(packs, packs, "gen3ou", bridge)
        changed = [(i, r["legacy_diffs"]) for i, r in enumerate(srows) if r["legacy_diffs"]]
        same = [r["packed"] for r in srows] == [v.get("packed") for v in vs]
        print(f"  4. our side: {len(packs)} packs built of {len(texts)}; the validator refused {len(refused)}; packs that "
              f"play differently once re-packed: {len(changed)}; one validator, two packs equal: {same}")
        if len(packs) != len(texts) or refused or changed or not same:
            bad += 1
            print(f"     FAIL our side: refused {refused[:5]}, changed {changed[:3]}")
        pastes = [texts[lab].strip() for lab in sorted(texts)]
        prow = showdown_packs(pastes, None, "gen3ou", bridge)
        defects = oracle_defects(pastes, [r["packed"] for r in prow], "gen3ou", bridge)
        disputed = [(sorted(texts)[i], x) for i, x in enumerate(defects) if x]
        print(f"  5. the peer's pack oracle: {len(pastes) - len(disputed)} of {len(pastes)} pastes pack as Showdown reads them")
        for lab, x in disputed:
            bad += 1
            print(f"     FAIL peer pack {lab}: {x}")
    print(f"\n{'COVERAGE-OK' if not bad else 'COVERAGE-FAIL'}: {bad} problem(s) over {len(PANELS) * 72} teams")
    return 1 if bad else 0


def load(spec_paths) -> int:
    from main.anchors import core_side
    from main.anchors.session import OurSideState
    from main.reads import spec as S
    from main.reads.models import recorded_step, spec_path

    bad = 0
    seen = {}
    for sp in spec_paths:
        s = S.load(sp)
        print(f"\n{Path(sp).name} ({s.read}), sha256 {s.sha256}")
        for g, grp in s.anchor.items():
            vals = set()
            for lab in grp.models:
                ref = s.models[lab].ref
                path = str(spec_path(ref.path))
                if path not in seen:
                    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                    state = OurSideState()
                    model = core_side.load_policy(path, "cpu", "auto", state)
                    seen[path] = (sha, state.model_loader, state.policy_mode, recorded_step(path))
                    del model
                sha, loader, mode, step = seen[path]
                ok = sha == ref.sha256
                bad += 0 if ok else 1
                vals.add((loader, mode))
                print(f"  {g:<8} {lab:<12} arm {s.models[lab].arm:<6} step {step:>11,} loader={loader:<8} "
                      f"policy_mode={mode:<6} sha256 {'=' if ok else '!='} spec  {path}")
            one = len(vals) == 1
            bad += 0 if one else 1
            print(f"  group {g}: {'ONE (model_loader, policy_mode)' if one else 'SPANS'} {sorted(vals)}")
    print(f"\n{'LOAD-OK' if not bad else 'LOAD-FAIL'}: {len(seen)} file(s), {bad} problem(s)")
    print(json.dumps({p: {"sha256": v[0], "model_loader": v[1], "policy_mode": v[2], "step": v[3]}
                      for p, v in sorted(seen.items())}, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["coverage"]:
        sys.exit(coverage())
    if len(a) >= 2 and a[0] == "load":
        sys.exit(load(a[1:]))
    print(__doc__)
    sys.exit(2)
