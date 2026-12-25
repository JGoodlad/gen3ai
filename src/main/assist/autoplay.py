"""May the add-on's Autoplay choose moves in this battle? The project's existing live-play policy, unweakened.

* a T28 halt refuses every server, a local one included (as every live entry point does);
* a LOCAL server (a loopback address, or the demo's own server on this box) is ours: allowed;
* on any other server Autoplay makes the account a BOT, rated game or not, and Smogon bans an unregistered one. So every
  public game needs ``main.ladder_guard`` to pass (the drift gate; in an agent session the owner's own approval) AND the
  owner's approval file to name this account as bot-registered: ``read_owner_approval`` checks both, and here it is asked
  of a person's session too. Only the owner writes that file.

One battle at a time on a public server (``LADDER_CONCURRENCY``) is the extension's to keep: it sees the rooms.
"""
from __future__ import annotations

import sys
from typing import Tuple

LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def is_local(host: str) -> bool:
    return host.strip("[]").lower() in LOCAL_HOSTS


def autoplay_verdict(*, host: str, battle_format: str, account: str, private: bool = False) -> Tuple[bool, str]:
    """``(allowed, why)``: the reason is shown in the panel either way. ``private``: the service itself says this server is
    one it runs on this box (``Service.private``)."""
    from main.ladder_guard import LadderRefused, check_ladder_policy, read_owner_approval
    from main.live.halt import HaltActive, refuse_if_halted
    try:
        refuse_if_halted("main.assist autoplay")
        if is_local(host) or private:
            return True, "a server on our own box"
        if not account.strip():
            return False, "the add-on does not know which account is playing"
        try:
            read_owner_approval(why=("Autoplay on a public server needs a bot-registered account",), account=account)
        except LadderRefused as exc:
            print(f"[assist] autoplay refused: {exc}", file=sys.stderr, flush=True)
            return False, (f"Smogon bans unregistered bots, and Autoplay would make {account} one. The owner's approval file on "
                           "the box does not name this account as a registered bot (the box's window says what is missing). "
                           "Advice still works.")
        permit = check_ladder_policy(battle_format=battle_format, account=account)
    except (HaltActive, LadderRefused) as exc:
        return False, str(exc)
    return True, f"{account} is registered as a bot, and the drift scan is green ({permit.drift.get('time')})"
