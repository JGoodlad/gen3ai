"""G1 REF-CAL, the Kakuna-calibrated files played against seven fixed references on three panels and the pool: the
cross driver its registration owes.

The registration is ``designs/research_state/measurements/g1_refcal_2026-12-19/PREREG.md`` (§3 the files, §5 the
cross and its four legs). Nothing here changes a number, a class or a rule of it, and nothing here carries a class:
the frozen rule file beside the PREREG (``refcal_rule.py``) reads the three panel legs' ``report.json``.

* :mod:`main.refcal.spec`: the committed file manifest (``files.json``: 47 calibrated files, 7 references), each
  file at its registered path and sha256, the four legs and their family / request names.
* :mod:`main.refcal.cross`: ONE rectangular cross, 47 x 7 cells x 500 mirrored pairs, played once a LEG at the
  files' play pin: plan, load step, driver and reader. A ``report.json`` with the matrix and each cell's pair
  counts; no statistic, no class.

The same cross plays for each registration in :data:`main.refcal.spec.REGISTRATIONS` (``--registration``; G1 is the
default; ``g3_sixes`` and ``h1_opp_t`` are a gate cross's six rows against the same count of references under
their own names, ``h2_xcal`` plays each row on its own panels, ``h1_opp_t_half`` is a REPORTED leg).
"""
