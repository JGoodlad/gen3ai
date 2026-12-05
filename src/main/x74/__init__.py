"""X74, X72's three swap lineages carried four more rounds and the dose read against Kakuna: the tools that gate its
first launch.

The registration is ``designs/research_state/measurements/x74_swap_dose_2026-12-04/PREREG.md`` (§15's row "the
archive step, the round cross, the floor's reader"). They are X72's tools (:mod:`main.x72.finals`,
:mod:`main.x72.cross`, :mod:`main.x72.floor`) run under X74's parameter set (:mod:`main.x74.spec`); each module here is a thin entry point, so
``python -m main.x74.<tool>`` is always X74's and never X72's. Its rule file ``x74_rule.py`` is a FROZEN record: no
module imports it, and the tests pin every restated value to it and to the PREREG.

* :mod:`main.x74.spec`: X74's tables (seeds, run names, round 0's files and their sha256, targets, names).
* :mod:`main.x74.finals`: the archive copies of a round's finals (§3) and their verification; round 0 is X72's
  round-4 archive copies.
* :mod:`main.x74.cross`: the round cross (§5); its ``h.json`` is the input of ``x74_rule.py decide-round``. The end
  crosses are NOT built for X74 (§15).
* :mod:`main.x74.floor`: the entropy floor's reader (§7).
"""
