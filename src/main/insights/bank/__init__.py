"""Trace-bank tests: trained models scored on banked games, nothing played.

``bank_pure`` (numpy only: the counting model, scores, game-resampled intervals, the swap, the protocol walker),
``bank_model`` (the model at its training pin, the trace index, the layout reader) and ``spec_model`` (the spectator
rows) are the library. The tests built on it: ``set_belief_*`` and ``stage_b_*`` (SET-BELIEF), ``e1_* / e3_* / e4_*``
(EXPLOSION), ``switch_*`` (SWITCH). What a test must do: ``designs/tools/insights.md`` §5.

A model must be run with the code of its TRAINING PIN, where this package does not exist: there the library is
made importable by path: a script loads ``pin_boot.py`` with ``runpy`` and calls ``as_package(<this directory>)``,
which registers this folder as ``main.insights.bank`` without running anything of the host tree's ``main.insights``.
So the library imports only itself and the pin's own modules (check a helper exists at the pin before using it).
"""
