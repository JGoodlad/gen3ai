"""X76, X74's three swap lineages carried up to eight more rounds (460M to 620M): the round tools that gate its first
launch.

The registration is ``designs/research_state/measurements/x76_swap_dose_2026-12-12/PREREG.md``. The tools are X72's
(:mod:`main.x72.finals`, :mod:`main.x72.cross`, :mod:`main.x72.floor`) run under X76's parameter set
(:mod:`main.x76.spec`), the third after X72's own and X74's; each module here is a thin entry point, so
``python -m main.x76.<tool>`` is always X76's and never X72's or X74's. Its rule file ``x76_rule.py`` is a FROZEN
record: no module imports it, and the tests pin every restated value to it and to the PREREG.

* :mod:`main.x76.spec`: X76's tables (seeds, run names, round 0's files and their sha256, targets, rounds, names).
* :mod:`main.x76.finals`: the archive copies of a round's finals and their verification; round 0 is X74's round-4
  archive copies.
* :mod:`main.x76.cross`: the round cross, played after every SECOND round (2, 4, 6, 8) against the finals of two
  rounds before; its ``h.json`` is the input of ``x76_rule.py decide-round``. With ``--end x74 | swap | c0``, the
  three REPORTED end crosses at the read round: a ``report.json``, no class.
* :mod:`main.x76.floor`: the entropy floor's reader.

No probe module: the registration lists the probe as not built.
"""
