"""X75's end-cross tables (``main.x75.spec``): every restated value against the PREREG's text, ``slots_L1.json``, the
L1 read spec and the research ledger; the three crosses' names; and the verification of a registered file on a
synthetic archive, with each way a file can be gone, moved or off its record refused. Nothing touches the box's
archive."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from main.x75 import spec as SP
from utils.paths import repo_path

DIR = repo_path("designs/research_state/measurements/x75_b1_dose_2026-12-07")
TEXT = " ".join((DIR / "PREREG.md").read_text().split())


def fmt(n: int) -> str:
    return f"{n:,}"


# ------------------------------------------------------------------------------------- the restated registration
def test_section_9_registers_three_crosses_of_nine_cells_at_4000_pairs_at_this_pin():
    assert ("**Three end crosses on the card**, X70's protocol at this pin (both sides greedy, batches of 500 pairs, "
            "schedule seed 0, `--oracle-reveal-mode off`, purpose `ab`, label `x75_b1_dose`), once each after the "
            "stop: the end files (each fork's last archived leg-end final) × the three archive parents' 300M finals, "
            "9 cells × 4,000 pairs; the end files × the three `nom` files, 9 × 4,000; the parents' finals × `nom`, "
            "9 × 4,000.") in TEXT
    assert "X70's `rect_stat` interval, no class." in TEXT
    assert (SP.LABEL, SP.PAIRS, SP.SEEDS) == ("x75_b1_dose", 4000, (5101, 5102, 5110))
    assert f"**Pin `{SP.PIN}`**: the lineages' training pin" in TEXT
    assert [k for k, _r, _c in SP.KINDS] == ["end_vs_l300", "end_vs_nom", "l300_vs_nom"]
    assert [(r, c) for _k, r, c in SP.KINDS] == [("end", "l300"), ("end", "nom"), ("l300", "nom")]


def test_section_15_names_the_three_families_and_the_pin():
    kinds = SP.x75_crosses()
    assert ("for three 3 × 3 matrices at pin `15136b61`, families `x75_end_vs_l300_h2h`, `x75_end_vs_nom_h2h`, "
            "`x75_l300_vs_nom_h2h`, with a load step before any game") in TEXT
    assert [c.family for c in kinds.values()] == ["x75_end_vs_l300_h2h", "x75_end_vs_nom_h2h", "x75_l300_vs_nom_h2h"]
    assert [c.request for c in kinds.values()] == ["x75_end_vs_l300", "x75_end_vs_nom", "x75_l300_vs_nom"]
    assert [c.cross for c in kinds.values()] == [c.request for c in kinds.values()]
    assert SP.PIN.startswith("15136b61") and len(SP.PIN) == 40
    assert [c.needs_nom for c in kinds.values()] == [False, True, True]
    for c in kinds.values():
        assert c.rule.startswith(f"{SP.PREREG} §9: REPORTED, decides nothing, no class: ")
        assert "9 cells x 4,000 mirrored pairs, once after the stop; X70's rect_stat interval" in c.rule
        assert SP.WHAT[c.rows] in c.rule and SP.WHAT[c.cols] in c.rule
    assert repo_path(SP.PREREG) == DIR / "PREREG.md"


def test_the_parents_300m_finals_are_section_2_1s_table():
    assert [p.run for p in SP.L300] == ["rb_b1c_s5101", "rb_b1c_s5102", "rb_b1c_s5110"]
    for i, p in enumerate(SP.L300, start=1):
        assert (f"| {i} | `{p.run}` | {fmt(p.step)}, `{p.sha256}` | `rb_x75_b1c_s{p.seed}` | {p.seed} |") in TEXT
        assert (p.group, p.rel, p.record) == ("l300", f"x75_b1_dose/parents/{p.run}", None)
    assert "gen3ai_archive/x75_b1_dose/parents/<parent>/` holds, for each parent, a byte copy" in TEXT


def test_the_end_files_are_each_forks_last_archived_leg_end_final():
    """Amendment 1: lineages 5101 and 5110 completed two legs (a 400M final), lineage 5102 one (its 350M final)."""
    marks = {5101: ("NOT-PLATEAUED-AT-BOUND", "400M", 2), 5102: ("PRECISION-STOP", "350M", 1),
             5110: ("NOT-PLATEAUED-AT-BOUND", "400M", 2)}
    for p in SP.END:
        label, mark, legs = marks[p.seed]
        assert f"| `{p.run}` | `{label}` | {mark} | {legs} |" in TEXT
        assert p.record == ("mark", int(mark[:-1]) * 1_000_000) and p.run == f"rb_x75_b1c_s{p.seed}"
        assert p.rel == f"x75_b1_dose/finals/L{mark[:-1]}/{p.run}" and p.group == "end"
        assert 0 <= p.step - p.record[1] <= 98_304                  # §16.12: a leg-end final's step, by the mark
    by = {p.seed: p for p in SP.END}
    # the 350M final: Amendment 1 item 3's row and slots_L1.json
    assert (f"| `d350_s5102` | `rb_x75_b1c_s5102` | `374f6e91a3416e9c4886011127c4e232ccef702e54f78bd892959eb4b4b7fb54` "
            f"| {fmt(by[5102].step)} | `{by[5102].sha256}` |") in TEXT
    assert json.loads((DIR / "slots_L1.json").read_text())["d350_s5102"] == by[5102].sha256
    # the two 400M finals: Amendment 1 item 4 names their steps and their place ...
    assert (f"the two 400M finals (5101 step {fmt(by[5101].step)}, 5110 step {fmt(by[5110].step)}, under "
            f"`finals/L400/`) are played in no Kakuna read under this registration and are reported in-house only "
            f"(§9)") in TEXT
    # ... and the research ledger's entry of 2026-12-12 the first eight hex digits of each
    ledger = " ".join(repo_path("designs/research_state/ledger.md").read_text().split())
    for seed in (5101, 5110):
        assert f"step {fmt(by[seed].step)} |" in ledger
        assert f"| the 400M final, sha256 `{by[seed].sha256[:8]}…` |" in ledger
    assert f"the 350M final, step {fmt(by[5102].step)}, sha256 `{by[5102].sha256[:8]}…`" in ledger


def test_the_nom_files_are_the_read_specs_pinned_refs():
    for name in ("read_spec_kakuna_L1.json", "read_spec_kakuna_L2.json", "read_spec_kakuna_L0.json"):
        models = json.loads((DIR / name).read_text())["models"]
        for p in SP.NOM:
            m = models[f"nom_s{p.seed}"]
            assert m["arm"] == "nom" and sorted(m["ref"]) == ["kind", "path", "sha256"]
            assert (m["ref"]["kind"], m["ref"]["sha256"]) == ("pinned", p.sha256)
            assert m["ref"]["path"].endswith(f"/gen3ai_archive/{p.rel}/final_model.zip")
    assert [p.run for p in SP.NOM] == [f"rb_x72_swapplat_s{s}" for s in (7341, 7342, 7343)]
    assert all(p.record == ("round", 4) and p.group == "nom" for p in SP.NOM)
    assert "| `nom` | 380M of another lineage | X72's three round-4 archive copies |" in TEXT
    assert all(0 <= p.step - 380_000_000 <= 98_304 for p in SP.NOM)


def test_nine_distinct_files_in_three_groups():
    every = [p for g in SP.GROUPS.values() for p in g]
    assert list(SP.GROUPS) == ["end", "l300", "nom"] and [len(g) for g in SP.GROUPS.values()] == [3, 3, 3]
    assert len({p.sha256 for p in every}) == 9 == len({p.rel for p in every})
    assert all(len(p.sha256) == 64 and int(p.sha256, 16) >= 0 for p in every)
    assert [p.seed for p in SP.END] == [p.seed for p in SP.L300] == list(SP.SEEDS)
    assert set(SP.WHAT) == set(SP.GROUPS)


# ------------------------------------------------------------------------------------- a synthetic archive
def make_file(archive: Path, p: SP.Pinned, body: bytes) -> SP.Pinned:
    """Write ``p``'s three files and its record under ``archive``; returns ``p`` at the stand-in's sha256."""
    d = archive / p.rel
    d.mkdir(parents=True, exist_ok=True)
    files = {SP.FINAL: body, "model_config.json": b"{\"config\": \"" + body + b"\"}",
             "metadata.json": b"{\"meta\": \"" + body + b"\"}"}
    for name, data in files.items():
        (d / name).write_bytes(data)
    sums = {name: SP.sha256_of(d / name) for name in files}
    if p.record is None:
        (d / "SHA256SUMS").write_text("".join(f"{sums[n]}  {n}\n" for n in sorted(sums))
                                      + f"{'0' * 64}  snapshots/summary.json\n")
    else:
        key, value = p.record
        (d / "finals.json").write_text(json.dumps({
            "schema": SP.FINALS_SCHEMA, key: value, "seed": p.seed, "run": p.run, "step": p.step,
            "source_dir": f"/models/{p.run}", "archived_at": "2026-12-12T12:00:00+00:00",
            "files": {n: {"sha256": sums[n], "bytes": len(files[n])} for n in files}}, indent=1))
    return dataclasses.replace(p, sha256=sums[SP.FINAL])


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """A synthetic archive holding the nine registered files under their registered paths, the tables' sha256
    replaced by the stand-ins' (``.archive``, ``.tmp``, ``.groups``)."""
    archive = tmp_path / "archive"
    monkeypatch.setenv("GEN3AI_ARCHIVE_DIR", str(archive))
    groups = {g: tuple(make_file(archive, p, f"{g} final {p.seed}".encode()) for p in ps)
              for g, ps in SP.GROUPS.items()}
    for g, ps in groups.items():
        monkeypatch.setitem(SP.GROUPS, g, ps)
    return SimpleNamespace(archive=archive, tmp=tmp_path, groups=groups)


def test_load_returns_the_three_verified_files_of_a_group_in_lineage_order(world):
    for g, ps in world.groups.items():
        got = SP.load(g)
        assert got == SP.load(g, world.archive) and [f.seed for f in got] == [p.seed for p in ps]
        assert [f.path for f in got] == [str(world.archive / p.rel / "final_model.zip") for p in ps]
        assert [(f.group, f.run, f.step, f.sha256) for f in got] == [(g, p.run, p.step, p.sha256) for p in ps]
    with pytest.raises(SP.SpecError, match="group 'd350' is not one of"):
        SP.load("d350")


def test_a_file_that_is_gone_is_refused_and_never_substituted(world):
    p = world.groups["end"][1]
    (p.dir() / SP.FINAL).unlink()
    with pytest.raises(SP.SpecError, match=r"rb_x75_b1c_s5102: .*final_model.zip is GONE \(PREREG §9 names this "
                                           r"file; nothing is substituted\)"):
        SP.load("end")
    SP.load("l300")                                                   # the other groups do not read it
    SP.load("nom")
    # the fork's OTHER archived final is not taken in its place: only the registered path is ever read
    other = world.archive / "x75_b1_dose/finals/L400/rb_x75_b1c_s5102"
    other.mkdir(parents=True)
    (other / SP.FINAL).write_bytes(b"end final 5102")
    with pytest.raises(SP.SpecError, match="is GONE"):
        SP.load("end")


@pytest.mark.parametrize("group, n, edit, why", [
    ("end", 0, lambda d: (d / "final_model.zip").write_bytes(b"retrained"),
     r"rb_x75_b1c_s5101: .*has sha256 .*not the registered .*: the archived file moved"),
    ("l300", 2, lambda d: (d / "final_model.zip").write_bytes(b"retrained"),
     r"rb_b1c_s5110: .*the archived file moved"),
    ("nom", 1, lambda d: (d / "finals.json").unlink(), r"rb_x72_swapplat_s7342: .*finals.json: unreadable"),
    ("end", 2, lambda d: (d / "model_config.json").write_bytes(b"{}"),
     r"rb_x75_b1c_s5110: .*model_config.json: its sha256 is not finals.json's"),
    ("end", 2, lambda d: (d / "metadata.json").unlink(), r"metadata.json: listed in finals.json and gone"),
    ("l300", 0, lambda d: (d / "SHA256SUMS").unlink(), r"rb_b1c_s5101: .*SHA256SUMS: unreadable"),
    ("l300", 1, lambda d: (d / "metadata.json").write_bytes(b"{}"), r"metadata.json: its sha256 is not SHA256SUMS's"),
    ("l300", 1, lambda d: (d / "model_config.json").unlink(), r"model_config.json: gone, or not in SHA256SUMS"),
])
def test_a_file_off_its_sha256_or_its_record_is_refused(world, group, n, edit, why):
    edit(world.groups[group][n].dir())
    with pytest.raises(SP.SpecError, match=why):
        SP.load(group)


@pytest.mark.parametrize("group, field, value, why", [
    ("end", "step", 400_043_738, r"names \{'step': 400043738\}, not \{'step': 400043737\}"),
    ("end", "mark", 350_000_000, r"names \{'mark': 350000000\}, not \{'mark': 400000000\}"),
    ("end", "run", "rb_x75_b1c_s5110", r"names \{'run': 'rb_x75_b1c_s5110'\}"),
    ("nom", "round", 3, r"names \{'round': 3\}, not \{'round': 4\}"),
    ("nom", "schema", "x72_finals_v0", r"names \{'schema': 'x72_finals_v0'\}"),
])
def test_a_finals_record_that_names_another_file_is_refused(world, group, field, value, why):
    path = world.groups[group][0].dir() / "finals.json"
    path.write_text(json.dumps(dict(json.loads(path.read_text()), **{field: value})))
    with pytest.raises(SP.SpecError, match=why):
        SP.load(group)


def test_a_record_that_pins_another_sha256_is_refused(world):
    p = world.groups["nom"][2]
    rec = json.loads((p.dir() / "finals.json").read_text())
    rec["files"][SP.FINAL]["sha256"] = "f" * 64
    (p.dir() / "finals.json").write_text(json.dumps(rec))
    with pytest.raises(SP.SpecError, match=r"records final_model.zip at sha256 ffffffffffff, not the registered"):
        SP.load("nom")
    q = world.groups["l300"][0]
    (q.dir() / "SHA256SUMS").write_text(f"{'e' * 64}  final_model.zip\n")
    with pytest.raises(SP.SpecError, match=r"SHA256SUMS: records final_model.zip at sha256 eeeeeeeeeeee"):
        SP.load("l300")


def test_every_problem_of_a_group_is_named_at_once(world):
    for p in world.groups["end"]:
        (p.dir() / SP.FINAL).unlink()
    with pytest.raises(SP.SpecError) as exc:
        SP.load("end")
    assert str(exc.value).count("is GONE") == 3
