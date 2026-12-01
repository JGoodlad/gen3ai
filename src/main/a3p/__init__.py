"""X35-A3′ (the A3 PREREG's §15, Amendment 1): the READ-side tools its §15.12 items 3 and 4 owe.

The registration is ``designs/research_state/measurements/x35_a3_main_exploiters_2026-11-16/PREREG.md`` §15. The
launch side (the kit arms, the chain items) is :mod:`main.x35.a3p`. The rule file ``a3prime/a3p_rule.py`` beside the
PREREG is the statistic and the classes of §15.4-§15.6: no module here restates its arithmetic, each RUNS it from the
file (:func:`main.a3p.units.rule`). Nothing here changes a number, a class or a rule of the registration.

* :mod:`main.a3p.units`: the six targets (the three A3′ finals, C0's finals s3501-s3503), each judged by its own
  record, and the rule file.
* :mod:`main.a3p.eprime`: E′'s driver (§15.4): the plan, the eleven new cells at X71's play commit with X71's banked
  C0 s3501 ``k0`` cell reused by hash, and ``eprime.json``, the rule's first input.
* :mod:`main.a3p.gf`: G-F's cells file and driver (§15.5): the three A3′ finals against the eight C0 finals,
  24 cells x 1,000 mirrored pairs at the play pin ``333a73dd``, and ``gf.json``, the rule's second input.
* :mod:`main.a3p.decide`: the verdict's verb (§15.6): the two files tied together, §15.9's labels and declared
  VOIDs, the rule's ``decide`` run from the file, the verdict written once.
"""
