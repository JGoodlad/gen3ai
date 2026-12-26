"""From the owner's own games to tested insights (``designs/tools/insights.md``; the operator's page is
``designs/tools/insights_runbook.md``).

    python -m main.insights pending        # what to do next, read from the files alone

A game's facts by code (``facts``), a review by an agent against a fixed prompt (``review_prompt.md``), a checker that
refuses a review whose numbers are not on the fact sheet (``review``), and a register of patterns whose counts are
derived from an append-only log (``register``). Everything about the owner's games is written under
``~/.cache/gen3ai/chrome_addon/insights/`` (mode 700) and nowhere else; the tests here write synthetic games.
"""
