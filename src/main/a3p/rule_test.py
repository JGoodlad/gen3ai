"""A3′'s rule file (``a3prime/a3p_rule.py``, run from its folder): every number against §15's own words, the
statistic against an independent restatement of ``power_a3p.py``'s arithmetic, X71's banked C0 unit, each class and
each band, and the ``decide`` verb. No game is played."""
from __future__ import annotations

import json
import math
import random
import shutil

import pytest
from scipy import stats

from main.a3p import units as U
from utils.paths import repo_path

DIR = repo_path("designs/research_state/measurements/x35_a3_main_exploiters_2026-11-16")
RULE_PATH = DIR / "a3prime" / "a3p_rule.py"
X71 = repo_path("designs/research_state/measurements/x71_exploitability_probe_2026-11-16/record")
COLS8 = (-1.4, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.4)


@pytest.fixture(scope="module")
def R():
    return U.rule()


def units(R, a3p, c0, **edit):
    return R["_units"](a3p, c0, **edit)


def grid(d):
    return [[50.0 + d + a + b for b in COLS8] for a in (-0.5, 0.0, 0.5)]


C0 = ((4180, 2320), (4170, 2330), (4190, 2310))                  # L +5.75 / +6.125 / +5.375
CLOSE = ((4180, 2180), (4170, 2190), (4190, 2170))               # L +2.25 / +2.625 / +1.875
FLAT = ((4180, 2322), (4170, 2326), (4190, 2314))
RISE = ((4180, 2500), (4170, 2510), (4190, 2490))


# ------------------------------------------------------------------------------------------- the registration
def test_every_number_of_the_rule_is_section_15s():
    R = U.rule()
    text = " ".join((DIR / "PREREG.md").read_text().split())
    for words in ("`k0` (the target against itself, the reference copy on the offense pin, 8,000 games, 1,600 a team) "
                  "and the responder's FINAL against the target (4,000 games, 800 a team)",
                  "g0 = 100 · wins(k0) / finished − 50, g = 100 · wins(responder) / finished − 50 (a tie is not a "
                  "win), **L_t = g − g0**. E′ = mean L over A3′'s three − mean L over C0's three. Welch's interval "
                  "at 90 % (two-sided) on the Satterthwaite df; each side's sample variance of its three L is "
                  "floored at one unit's binomial variance, 2500/4000 + 2500/8000 = 0.9375 pp²",
                  "**\"The hole CLOSES\" iff the interval's upper end < −0.05 pp; \"NO FALL\" iff the upper end > "
                  "+0.05 pp; `MORE-EXPLOITABLE` (a label) iff the lower end > +0.05 pp.** An end within 0.05 pp of "
                  "its boundary satisfies neither side and is recorded in `near_boundary`",
                  "if mean L(C0) − 1.96 · √(max(s²_C0, 0.9375) / 3) ≤ +0.05 pp, the responders gained nothing on "
                  "the control and the read is `INCONCLUSIVE`",
                  "The three A3′ finals × the eight C0 finals, 1,000 mirrored pairs a cell (24 cells, 48,000 games), "
                  "both greedy, `rect_stat` at 95 % as A3 §5.2 registers; **FAIL iff the upper end < −2.05 pp; it "
                  "HOLDS iff the upper end > −1.95 pp**; between, `near_boundary`",
                  "**R1 (the population score) is DROPPED for A3′.**",
                  "| `ROBUSTNESS-GAIN` | the hole CLOSES and G-F HOLDS |", "| `TRADE` | the hole CLOSES and G-F FAILs |",
                  "| `NO-FALL` | the upper end > +0.05 pp (label `MORE-EXPLOITABLE` iff the lower end > +0.05 pp) |",
                  "| `INCONCLUSIVE` | an unrepaired VOID; a cell missing, without a finished game or with > 25 % "
                  "unfinished (a timeout is never an outcome); the control did not respond; G-F missing; a "
                  "`near_boundary` end on E′ or (when the hole closes) on G-F |"):
        assert words in text, words
    assert (R["G0"], R["G"], R["FLOOR_PP2"], R["E_LEVEL"], R["BAND_PP"], R["Z_RESPONDED"]) == (
        8000, 4000, 0.9375, 0.90, 0.05, 1.96)
    assert (R["GF_PAIRS"], R["GF_LEVEL"], R["GF_BAR_PP"], R["C0_FINALS"], R["TIMEOUT_BAR"]) == (1000, 0.95, -2.0, 8, 0.25)
    assert (R["SIDES"], R["SEEDS"], R["CELLS"]) == (("a3p", "c0"), ("3501", "3502", "3503"), ("k0", "r"))
    assert {R[k] for k in ("ROBUSTNESS_GAIN", "TRADE", "NO_FALL", "INCONCLUSIVE", "MORE_EXPLOITABLE")} == {
        "ROBUSTNESS-GAIN", "TRADE", "NO-FALL", "INCONCLUSIVE", "MORE-EXPLOITABLE"}
    power = (DIR / "a3prime" / "power_a3p.py").read_text()
    assert "FLOOR1 = 2500 / 4000 + 2500 / 8000" in power and "stats.t.ppf(0.95, df)" in power


def test_the_self_check_is_ok_and_reproduces_x71s_banked_c0_learned_gap(R):
    res = R["self_check"]()
    assert res["self_check"] == "OK" and res["problems"] == []
    x = res["x71_banked_c0_s3501"]
    assert round(x["l_pooled_pp"], 2) == 5.66 and [round(v, 2) for v in x["l_pp"].values()] == [4.93, 6.4]
    banked = json.loads((X71 / "read" / "x71_verdict_read2.json").read_text())["targets"]["c0"]
    assert x["l_pooled_pp"] == pytest.approx(100.0 * banked["L"], abs=1e-9)
    assert round(res["ce3d_banked_3x8_vs_the_c0_finals"]["delta_hat_pp"], 2) == 3.97
    log = json.loads((DIR / "a3prime" / "selfcheck_a3p.log").read_text())
    assert (log["self_check"], log["cases"], log["x71_banked_c0_s3501"]) == (
        "OK", json.loads(json.dumps(res["cases"])), x)             # the banked log is this file's output


def test_a_banked_x71_chunk_that_changed_is_refused(R, tmp_path, monkeypatch):
    rec = tmp_path / "record"
    shutil.copytree(X71, rec)
    monkeypatch.setitem(R["x71_c0"].__globals__, "X71_RECORD", rec)
    assert round(R["x71_c0"]()["l_pooled_pp"], 2) == 5.66
    f = rec / "read" / "ledger" / "c0__r7112.json"
    doc = json.loads(f.read_text())
    next(iter(doc["counts"].values()))["wins"] += 1
    f.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="c0__r7112.json no longer matches X71's SHA256SUMS"):
        R["x71_c0"]()


# ------------------------------------------------------------------------------------------------ the statistic
def _welch_like_the_power_script(a, c):
    """``power_a3p.py``'s arithmetic on one draw (k = 3, n_r = 1), restated with scipy: the test's own copy."""
    k, floor = 3, 2500 / 4000 + 2500 / 8000

    def var(xs):
        m = sum(xs) / k
        return sum((x - m) ** 2 for x in xs) / (k - 1)

    va, vc = max(var(a), floor) / k, max(var(c), floor) / k
    se = math.sqrt(va + vc)
    df = (va + vc) ** 2 / (va ** 2 / (k - 1) + vc ** 2 / (k - 1))
    q = float(stats.t.ppf(0.95, df))
    e = sum(a) / k - sum(c) / k
    return e, e - q * se, e + q * se, df


def test_e_prime_is_the_power_scripts_welch_with_the_constant_floor(R):
    rng = random.Random(20261201)
    for _ in range(200):
        sd = rng.choice((0.2, 1.0, 3.0))
        a, c = [rng.gauss(2.0, sd) for _ in range(3)], [rng.gauss(5.7, sd) for _ in range(3)]
        st = R["e_from_l"](a, c)
        e, lo, hi, df = _welch_like_the_power_script(a, c)
        assert (st["e_prime_pp"], st["df"]) == pytest.approx((e, df), abs=1e-9)
        assert st["interval90_pp"] == pytest.approx([lo, hi], abs=1e-9)
        assert st["closes"] == (hi < -0.05) and st["no_fall"] == (hi > 0.05) and st["more_exploitable"] == (lo > 0.05)


def test_a_unit_is_the_learned_gap_and_the_raw_gap_and_k0_are_reported_without_a_class(R):
    st = R["e_prime"](units(R, CLOSE, C0))
    assert st["g0_pp"]["c0"] == pytest.approx([2.25, 2.125, 2.375]) and st["g_pp"]["c0"] == pytest.approx([8.0, 8.25, 7.75])
    assert st["l_c0_pp"] == pytest.approx([5.75, 6.125, 5.375]) and st["l_a3p_pp"] == pytest.approx([2.25, 2.625, 1.875])
    assert st["e_prime_pp"] == pytest.approx(-3.5) and st["floor_on_bound"] and st["floor_off_bound"]
    half = float(stats.t.ppf(0.95, 4)) * math.sqrt(2 * 0.9375 / 3)
    assert st["interval90_pp"] == pytest.approx([-3.5 - half, -3.5 + half]) and st["closes"]
    # the control: mean L(c0) - 1.96 * sqrt(max(s2, 0.9375) / 3)
    assert st["control"]["lower_pp"] == pytest.approx(5.75 - 1.96 * math.sqrt(0.9375 / 3)) and st["control"]["responded"]
    rep = st["reported"]
    assert rep["decides"] == "nothing" and rep["e_raw_pp"] == pytest.approx(-3.5) and rep["dk0_pp"] == pytest.approx(0.0)
    raw_half = float(stats.t.ppf(0.95, 4)) * math.sqrt(2 * (2500 / 4000) / 3)           # one g's binomial floor
    assert rep["e_raw_interval90_pp"] == pytest.approx([-3.5 - raw_half, -3.5 + raw_half])
    k0_half = float(stats.t.ppf(0.95, 4)) * math.sqrt(2 * (2500 / 8000) / 3)
    assert rep["dk0_interval90_pp"] == pytest.approx([-k0_half, k0_half])
    # a k0 that moves changes L and E′ but not E_raw: the learned gap subtracts the target's own zero
    moved = R["e_prime"](units(R, CLOSE, C0, **{"a3p.3501.k0": [4340, 8000, 8000]}))
    assert moved["l_a3p_pp"][0] == pytest.approx(0.25) and moved["reported"]["e_raw_pp"] == pytest.approx(-3.5)
    assert moved["reported"]["dk0_pp"] == pytest.approx(2.0 / 3)


def test_g_f_is_a3s_rect_stat_at_95_percent_with_the_band_around_minus_two(R):
    hh = json.loads((repo_path("designs/research_state/measurements/ce3d_magnet_screen_2026-11-11/record/deciding")
                     / "h.json").read_text())["h_pp"]
    g = R["guard_f"](hh)
    assert round(g["d_pp"], 2) == 3.97 and [round(v, 2) for v in g["interval90_pp"]] == [3.31, 4.63]
    assert g["holds"] and not g["fail"] and g["interval95_pp"][0] < g["interval90_pp"][0]
    base = R["guard_f"](grid(-5.0))
    for at, fail, holds in ((-2.051, True, False), (-2.049, False, False), (-2.0, False, False),
                            (-1.951, False, False), (-1.949, False, True)):
        st = R["guard_f"]([[v - base["interval95_pp"][1] + at for v in line] for line in grid(-5.0)])
        assert (st["fail"], st["holds"], bool(st["near_boundary"])) == (fail, holds, not (fail or holds)), at


# --------------------------------------------------------------------------------------------------- the classes
@pytest.mark.parametrize("a3p, gf, extra, cls, labels", [
    (CLOSE, 0.5, {}, "ROBUSTNESS-GAIN", []),
    (CLOSE, -5.0, {}, "TRADE", []),
    (FLAT, 0.5, {}, "NO-FALL", []),
    (FLAT, -5.0, {}, "NO-FALL", []),
    (RISE, 0.5, {}, "NO-FALL", ["MORE-EXPLOITABLE"]),
    (CLOSE, None, {}, "INCONCLUSIVE", []),
    (FLAT, None, {}, "INCONCLUSIVE", []),
    (CLOSE, 0.5, {"void": ["a3p s3502: K9(b) not PASS"]}, "INCONCLUSIVE", []),
    (CLOSE, 0.5, {"lr_moved": ["3501", "3503"]}, "ROBUSTNESS-GAIN", ["LR-MOVED (a3p s3501)", "LR-MOVED (a3p s3503)"]),
    (RISE, 0.5, {"lr_moved": ["3502"]}, "NO-FALL", ["MORE-EXPLOITABLE", "LR-MOVED (a3p s3502)"])])
def test_the_classes(R, a3p, gf, extra, cls, labels):
    read = dict({"units": units(R, a3p, C0)}, **extra)
    if gf is not None:
        read["gf_h_pp"] = grid(gf)
    d = R["decide"](read)
    assert (d["outcome"], d["labels"]) == (cls, labels), d["reasons"]
    assert bool(d["reasons"]) == (cls == "INCONCLUSIVE")
    if "void" in extra:
        assert d["reasons"] == ["an unrepaired VOID: a3p s3502: K9(b) not PASS"] and "e" not in d


def test_a_control_that_did_not_respond_is_inconclusive_whatever_e_prime_reads(R):
    dead = ((4180, 2092), (4170, 2086), (4190, 2096))                 # L(c0) +0.05 / +0.025 / +0.025
    d = R["decide"]({"units": units(R, ((4180, 1900), (4170, 1910), (4190, 1890)), dead), "gf_h_pp": grid(0.5)})
    assert d["outcome"] == "INCONCLUSIVE" and d["e"]["closes"] and not d["e"]["control"]["responded"]
    assert "the control did not respond" in d["reasons"][0]


def test_a_near_boundary_end_on_e_prime_is_inconclusive_and_on_g_f_only_when_the_hole_closes(R):
    base = R["e_from_l"]([2.0, 2.4, 1.6], [5.7, 6.0, 5.4])
    for end, at, closes, no_fall, more in ((1, -0.051, True, False, False), (1, -0.049, False, False, False),
                                           (1, 0.049, False, False, False), (1, 0.051, False, True, False),
                                           (0, 0.049, False, True, False), (0, 0.051, False, True, True)):
        st = R["e_from_l"]([v - base["interval90_pp"][end] + at for v in base["l_a3p_pp"]], base["l_c0_pp"])
        assert (st["closes"], st["no_fall"], st["more_exploitable"]) == (closes, no_fall, more), (end, at)
        assert bool(st["near_boundary"]) == (abs(at) < 0.05)
    # through decide: counts whose upper end lands inside the band cannot be built by hand, so the stat is patched
    near_hi = dict(base, closes=False, no_fall=False, near_boundary=["E′ upper end -0.0100 pp is within 0.05 pp of +0"])
    glob = R["decide"].__globals__
    real = glob["e_prime"]
    try:
        glob["e_prime"] = lambda u: near_hi
        d = R["decide"]({"units": units(R, CLOSE, C0), "gf_h_pp": grid(0.5)})
    finally:
        glob["e_prime"] = real
    assert d["outcome"] == "INCONCLUSIVE" and d["reasons"] == ["near a boundary: " + near_hi["near_boundary"][0]]
    g = R["guard_f"](grid(-5.0))
    near_gf = [[v - g["interval95_pp"][1] - 2.0 for v in line] for line in grid(-5.0)]
    closing = R["decide"]({"units": units(R, CLOSE, C0), "gf_h_pp": near_gf})
    assert closing["outcome"] == "INCONCLUSIVE" and closing["reasons"][0].startswith("the hole CLOSES; near a boundary")
    assert R["decide"]({"units": units(R, FLAT, C0), "gf_h_pp": near_gf})["outcome"] == "NO-FALL"


@pytest.mark.parametrize("edit, why", [
    ({"a3p.3502.k0": None}, "units.a3p.3502.k0: missing"),
    ({"c0.3503.r": None}, "units.c0.3503.r: missing"),
    ({"a3p.3501.r": [0, 0, 4000]}, "units.a3p.3501.r: no finished game"),
    ({"c0.3501.k0": [2900, 5999, 8000]}, "units.c0.3501.k0: 2001 of 8000 games unfinished (> 25%)"),
    ({"a3p.3501.r": [218, 400, 400]}, "units.a3p.3501.r: 400 games attempted; the registered cell is 4000"),
    ({"a3p.3501.k0": [2090, 4000, 4000]}, "units.a3p.3501.k0: 4000 games attempted; the registered cell is 8000"),
    ({"a3p.3501.r": [4001, 4000, 4000]}, "is not a count"),
    ({"a3p.3501.r": [2000.0, 4000, 4000]}, "is not [wins, finished, attempted]")])
def test_an_unreadable_cell_is_inconclusive_and_named(R, edit, why):
    d = R["decide"]({"units": units(R, CLOSE, C0, **edit), "gf_h_pp": grid(0.5)})
    assert d["outcome"] == "INCONCLUSIVE" and any(why in r for r in d["reasons"]), d["reasons"]
    assert "e" not in d                                               # no statistic on an incomplete read
    exact = R["decide"]({"units": units(R, CLOSE, C0, **{"c0.3501.k0": [3135, 6000, 8000]}), "gf_h_pp": grid(0.5)})
    assert exact["outcome"] != "INCONCLUSIVE"                         # 25 % exactly is read: the bar is > 25 %


@pytest.mark.parametrize("h", [None, [], [line[:3] for line in grid(0.5)], grid(0.5)[:2], [[float("nan")] * 8] * 3,
                               [[101.0] * 8] * 3])
def test_a_missing_or_malformed_g_f_is_inconclusive(R, h):
    for a3p in (CLOSE, FLAT):
        d = R["decide"]({"units": units(R, a3p, C0), "gf_h_pp": h})
        assert d["outcome"] == "INCONCLUSIVE" and "g_f" not in d and "G-F" in d["reasons"][0]
    for bad in ({"a3p": units(R, CLOSE, C0)["a3p"]}, None,
                {s: {k: v for k, v in units(R, CLOSE, C0)[s].items() if k != "3503"} for s in ("a3p", "c0")}):
        assert R["decide"]({"units": bad, "gf_h_pp": grid(0.5)})["outcome"] == "INCONCLUSIVE"


# ---------------------------------------------------------------------------------------------------- the verb
def test_the_rule_files_own_decide_takes_one_read_and_classifies_it(R, tmp_path, capsys):
    read = tmp_path / "read.json"
    main = R["main"]
    read.write_text(json.dumps({"units": units(R, CLOSE, C0), "gf_h_pp": grid(0.5), "lr_moved": ["3502"]}))
    assert main(["a3p_rule.py", "decide", str(read)]) == 0
    v = json.loads(capsys.readouterr().out)
    assert v["outcome"] == "ROBUSTNESS-GAIN" and v["labels"] == ["LR-MOVED (a3p s3502)"]
    read.write_text(json.dumps({"units": units(R, CLOSE, C0), "gf_h_pp": grid(0.5), "void": ["a3p s3501: K9(b)"]}))
    assert main(["a3p_rule.py", "decide", str(read)]) == 6
    assert json.loads(capsys.readouterr().out)["outcome"] == "INCONCLUSIVE"
    for bad in (["a3p_rule.py", "decide"], ["a3p_rule.py", "decide", str(read), str(read)], ["a3p_rule.py", "nonsense"],
                ["a3p_rule.py", "self-check", "extra"]):
        assert main(bad) == 2
