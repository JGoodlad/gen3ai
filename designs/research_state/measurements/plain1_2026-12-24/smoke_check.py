"""PLAIN-1's CPU smoke, read from its records (PREREG §13): python smoke_check.py [<smoke dir>] > smoke.log ; exit 0 iff all hold.
No win or evaluation figure is read, and no score of the play step."""
import json
import sys
from pathlib import Path

import arm_guard as G
from main.b1 import lr_report as LR

W = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / ".cache/gen3ai/plain1_smoke")
RUN = W / "models/rb_plain1smoke"
bad = []


def hold(ok, what):
    print(("ok      " if ok else "PROBLEM ") + what)
    if not ok:
        bad.append(what)


md = json.loads((RUN / "metadata.json").read_text())
cfg = json.loads((RUN / "model_config.json").read_text())
lever = json.loads((Path(__file__).resolve().parent / "fresh_arm_plain1.json").read_text())
hold(md["num_timesteps"] >= 20000, f"the run reached step {md['num_timesteps']:,} over a kill, a restart and the phase-2 form")
hold(md["lineage"]["role"] == "fresh" and md["lineage"].get("fork_parent") is None, "its lineage is still FRESH with no fork parent")
hold(len(md["pin_history"]) == 1, f"one pin entry ({md['pin_history'][0]['git_hash'][:12]}, torch {md['pin_history'][0].get('torch')})")
cli = md["cli_args"]
off = {k: cli.get(k) for k in lever["declared_keys"]}
want = {"d_model": 256, "trunk_ffn_dim": 512, "damage_op": False, "edge_bias_families": "off", "move_belief_mode": "off", "spread_belief": False,
        "item_belief": False, "t0_species_prior": False, "entity_topk_seats": 0, "value_entity_pool": False, "opp_intent_coef": 0.0, "opp_belief_aux_coef": 0.0}
hold(all(off[k] == v for k, v in want.items()), "after the restart and the phase-2 resume (which types no lever flag) the last process still ran the plain arm")
hold(cfg.get("d_model") == 256 and cfg.get("history_events") is True and cfg.get("damage_op") is False, "model_config.json: 256 wide, history on, no damage operator")
zips = sorted((RUN / "checkpoints").glob("*_steps.zip")) + [RUN / "final_model.zip"]
for z in (zips[0], zips[-1]):
    p = G.weights(z)
    hold(not p, f"weights guard on {z.name}: {p or 'the plain network, finite'}")
from utils.paths import main_models_dir  # noqa: E402
ctl = G.weights(sorted((main_models_dir() / "rb_b1c_s5101/checkpoints").glob("checkpoint_5000????_steps.zip"))[0])
hold(any("specialised" in x for x in ctl) and any("not the registered" in x for x in ctl), "the same guard REFUSES a production network (C's 50M file)")
tags = ("rust_env/games_ended", "rollout/collect_decisions", LR.UPDATE_TAG, LR.COLLECT_TAG, LR.LR_TAG, LR.KL_TAG)
s, *_ = LR.load_tags(RUN, set(tags).__contains__)
hold(all(s.get(t) for t in tags if t != LR.UPDATE_TAG), f"the scalars the looks read are logged by the plain arm: { {t: len(s.get(t, {})) for t in tags} }")
print(f"note     {LR.UPDATE_TAG} is written by the compile controller, so only on the card (agents/model/compile_control.py): the driver's PACE line at 2M reads it first")
status = (W / "smoke.status").read_text()
hold("play: exit 0" in status, "one engine at the pin plays the plain final against a banked 50M control file")
print("SMOKE-CHECK:", "OK" if not bad else f"{len(bad)} PROBLEM(S)")
sys.exit(0 if not bad else 3)
