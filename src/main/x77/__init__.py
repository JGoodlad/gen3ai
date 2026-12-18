"""X77, X76's three swap lineages carried up to eight more rounds (620M to 780M), launched only under its PREREG
§0's launch condition: the tools its registration lists as not built.

The registration is ``designs/research_state/measurements/x77_swap_dose_2026-12-18/PREREG.md`` (§15). The round
tools are X72's (:mod:`main.x72.finals`, :mod:`main.x72.cross`, :mod:`main.x72.floor`) run under X77's parameter set
(:mod:`main.x77.spec`), the fourth after X72's own, X74's and X76's; ``finals``, ``cross``, ``floor`` and ``slots``
(X76's slots code under X77's set) are thin entry points and ``probe`` holds X77's own pooling rule over the shared
probe code, so ``python -m main.x77.<tool>`` is always X77's and never another registration's. Its rule file ``x77_rule.py`` is a
FROZEN record: no module imports it, and the tests pin every restated value to it and to the PREREG.

The modules and what each is for: ``designs/tools/x77_tools.md``.
"""
