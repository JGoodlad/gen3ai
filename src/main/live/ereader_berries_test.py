"""The e-Reader berries (`gen3_ereader_berries_v1`, ``src/rust_sim/src/encoder/slot.rs``): the encoder reads a held
one as an item of unknown identity, for six declared names. That rule must be unreachable from the pin: the pinned
Showdown's own validator rejects each of the six, and the project's item data holds none, so no validated team, no
pool team and no training row can carry one.
"""
import json
import re
import subprocess

import pytest

from utils.paths import repo_path, src_path

pytestmark = pytest.mark.integration

_VALIDATE = r"""
const { Teams, TeamValidator } = require(process.argv[1] + '/dist/sim');
const v = new TeamValidator('gen3ou');
const out = {};
for (const item of JSON.parse(process.argv[2])) {
  const set = { name: 'Snorlax', species: 'Snorlax', item, ability: 'Immunity', moves: ['bodyslam'], nature: 'Hardy',
    evs: { hp: 84, atk: 84, def: 84, spa: 84, spd: 84, spe: 84 }, level: 100, gender: 'M' };
  out[item] = v.validateTeam([set]);
}
console.log(JSON.stringify(out));
"""


def declared() -> list:
    """The six names, read from the ONE place that declares them."""
    src = src_path("rust_sim", "src", "encoder", "slot.rs").read_text()
    body = re.search(r"pub const EREADER_BERRIES: \[&str; 6\] =\s*\[([^\]]+)\]", src).group(1)
    return re.findall(r'"([a-z]+)"', body)


def test_the_declaration_names_six_berries_and_its_upstream_commit():
    names = declared()
    assert sorted(names) == ["drashberry", "eggantberry", "ginemaberry", "pumkinberry", "tougaberry", "yagoberry"]
    src = src_path("rust_sim", "src", "encoder", "slot.rs").read_text()
    assert "7a11af514" in src and "2026-12-22" in src


def test_the_project_item_data_holds_none_of_them():
    from agents import gen3_data
    items = set(gen3_data.items.raw())
    assert "leftovers" in items and not items & set(declared())


def test_the_pinned_validator_rejects_each_of_them():
    proc = subprocess.run(["node", "-e", _VALIDATE, str(repo_path("deps", "pokemon-showdown")), json.dumps(declared() + ["leftovers"])],
                          capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    problems = json.loads(proc.stdout)
    assert problems.pop("leftovers") is None, "the control item must validate"
    for name, why in problems.items():
        assert why and any("item" in w.lower() for w in why), f"the pinned validator accepts a held {name}: {why}"
