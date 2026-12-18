"""One SWAP-LINEAGE registration's parameter set: what :mod:`main.x72.finals`, :mod:`main.x72.cross` and
:mod:`main.x72.floor` need to know about a registration, so that X72, X74 (X72's three lineages carried four more
rounds), X76 (X74's, carried up to eight more) and X77 (X76's, up to eight more again) run ONE archive step, ONE
round cross and ONE floor reader.

A spec holds only what differs between registrations: the lineages' seeds and run names, round 0's files and their
REGISTERED sha256, round 0's target step, the most rounds it registers, how often its round cross is played, the
archive dir, the registration and its frozen rule file, the cross's names. What every registration fixes to the same
value (the training pin, +20M a round, the four archived files, the lever, the play pin and the cross's protocol)
stays a module constant of the shared code, and each registration's tests pin it to its own PREREG.

Each registration's tables are module constants of its own package, and its spec is BUILT from them at each call
(:func:`main.x72.finals.x72_spec`, :func:`main.x74.spec.x74_spec`, :func:`main.x76.spec.x76_spec`,
:func:`main.x77.spec.x77_spec`): a test that
replaces a table (stand-in finals under the registered names) is seen by every tool. The CLIs bind the registration
by module name, never by a flag: ``python -m main.x72.<tool>`` is X72's, ``python -m main.x74.<tool>`` is X74's,
``python -m main.x76.<tool>`` is X76's, ``python -m main.x77.<tool>`` is X77's, so no chain can read one
registration under another's names by leaving a flag out.

STDLIB ONLY (it sits under the cross's plan, which must not open a CUDA context).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional, Tuple

from utils.paths import gen3ai_archive_dir


@dataclass(frozen=True)
class LineageSpec:
    #: the registration's name in messages ("X72") and its tag, the prefix of every name it registers ("x72":
    #: request ``x72_r<k>``, family ``x72_round_h2h``, the CLI ``python -m main.x72.<tool>``)
    name: str
    tag: str
    #: the registration and its frozen rule file (repo-relative)
    prereg: str
    rule_file: str
    #: the lineages' seeds, in lineage order, and the run name of a lineage (``run_fmt.format(seed=...)``)
    seeds: Tuple[int, ...]
    run_fmt: str
    #: lineage seed -> (the run whose final is the lineage's ROUND 0, the REGISTERED sha256 of that final). Round 1
    #: FORKS that file, so it is also what every round's ``lineage.fork_parent.sha256`` must name.
    parents: Mapping[int, Tuple[str, str]]
    #: round 0's target step; round k's is this + 20M k
    round0_target: int
    #: the archive copies live under ``<gen3ai archive>/<archive_subdir>/finals/r<k>/<run>/``
    archive_subdir: str
    #: the h2h ``--label`` of the round cross
    label: str
    #: where round 0's files are read: None = the parent's final in the run archive (``models/<run>/``); ``(spec, k)``
    #: = round ``k``'s ARCHIVE COPIES of that registration (re-verified by its own record), at ``parents``' sha256
    round0_from: Optional[Tuple[Callable[[], "LineageSpec"], int]] = None
    #: whether the registration's REPORTED end crosses (``cross --end``) are built for it. Their kinds
    #: (:func:`main.x72.cross.ends`): ``swap`` (the banked swap finals), ``c0`` (the eight C0 finals) and, for a
    #: registration whose round 0 is another's archive copies, that registration's tag (X74: ``x72``; X76: ``x74``;
    #: X77: ``x76``, played at more rounds than the read round: its cumulative cross)
    end_crosses: bool = False
    #: whether the registration prints its C0 end cross BESIDE CE-3d's banked +3.97 pp (X72's §9 does; X74's does not)
    c0_beside: bool = False
    #: the most rounds the registration runs: its rounds are 1..max_rounds, round 0 its start [x7N_rule.MAX_ROUNDS]
    max_rounds: int = 4
    #: how many rounds back the ROUND cross's columns are, and so how often a cross is played: round k's finals x
    #: round (k - cross_back)'s, only when k is a multiple of it (X72, X74: 1, every round; X76, X77: 2, a look
    #: every second round) [x76_rule.LOOK_ROUNDS, x77_rule.LOOK_ROUNDS]
    cross_back: int = 1
    #: the trunk precision a round's OWN record must show (``model_config.json`` and ``metadata.json``'s
    #: ``cli_args``), for a registration whose every launch TYPES one (X76, X77: ``fp32``); None = the record check does
    #: not read it (X72, X74)
    trunk_precision: Optional[str] = None
    #: whether the end cross against the registration's OWN round 0 is CUMULATIVE: played at MORE rounds than the read
    #: round (X77's §9: every archived even round from 4 to the read round K, and K itself when K is odd), so its
    #: family's registered rule text says "a round's finals", never "the read finals". X72, X74, X76: False
    cumulative_end: bool = False

    def run_name(self, seed: int) -> str:
        return self.run_fmt.format(seed=seed)

    @property
    def family(self) -> str:
        return f"{self.tag}_round_h2h"

    @property
    def rehearsal_family(self) -> str:
        return f"{self.tag}_rehearsal_h2h"

    def request(self, k: int) -> str:
        return f"{self.tag}_r{k}"

    def module(self, tool: str) -> str:
        """``python -m <this>`` runs ``tool`` for this registration."""
        return f"main.{self.tag}.{tool}"

    def archive_root(self) -> Path:
        return gen3ai_archive_dir() / self.archive_subdir / "finals"

    def rule_name(self) -> str:
        return Path(self.rule_file).name

    def root(self) -> "LineageSpec":
        """The registration these lineages START in: the one whose round 0 is the banked swap finals themselves."""
        sp = self
        while sp.round0_from is not None:
            sp = sp.round0_from[0]()
        return sp
