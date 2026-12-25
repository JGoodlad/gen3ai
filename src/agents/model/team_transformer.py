"""The trunk: edge-biased attention (EdgeBias, BiasedEncoderLayer), TeamTransformer, and the event-seat consumer.

Split out of `features_extractor.py` 2026-08-16 (one responsibility per file); that module
re-exports every name here, so historical import paths still resolve.
"""
from agents.model.extractor_ctx import (Embeddings, ExtractorContext, NUM_TOKEN_TYPES, NUM_TOKEN_TYPES_STATIC,
                                        TOKEN_TYPE_FIELD, TOKEN_TYPE_GLOBAL, TOKEN_TYPE_OUR_SIDE,
                                        TOKEN_TYPE_OUR_TEAM, TOKEN_TYPE_THEIR_SIDE, TOKEN_TYPE_THEIR_TEAM)
from agents.model.dense_attn_bias import dense_attn_bias
from agents.model.trunk_kffn import TrunkRound, build_kind_ffn
from agents.model.trunk_kffn import check_mode as check_kffn_mode
from agents.model.board_tokens import (BOARD_SEATS_LEGACY, BOARD_SEATS_STATIC, FIELD_DIM, N_BOARD_TOKENS_STATIC,
                                       SIDE_DIM, board_offsets, field_features, side_features)
assert (TOKEN_TYPE_THEIR_SIDE, TOKEN_TYPE_FIELD) == (TOKEN_TYPE_OUR_SIDE + 1, TOKEN_TYPE_OUR_SIDE + 2), \
    "TeamTransformer.board_tokens reads the three board types as one consecutive arange"
import torch
from torch.utils.checkpoint import checkpoint
from typing import Callable, Dict, Any, List, Optional, Tuple
from agents.observation.constants import (
    TEAM_SIZE,
    GLOBAL_ENV_DIM,
    EVENT_COL,
)

from agents.model.arch_constants import (
    D_MODEL,
    TRANSFORMER_N_LAYERS,
    TRANSFORMER_N_HEADS,
    TRANSFORMER_FFN_DIM,
    ffn_base,
)


class BiasedEncoderLayer(TrunkRound):
    """gen3_edge_bias_trunk_v1 (v56, Stage 2 of the entity generation): a TransformerEncoderLayer
    clone (post-LN, ReLU, dropout 0 — the literal production kwargs) whose self-attention takes an
    ADDITIVE per-pair per-head float bias `[B, H, n, n]` via `F.scaled_dot_product_attention`'s
    additive-mask path — exactly "logits += bias" pre-softmax. This is the delivery mechanism for
    computed physics as attention EDGES (the closed Stage-2 spike — `entity_spike_benchmark.py`,
    now in git history only — proved the kernel:
    matches a float64 softmax(logits+bias) reference at 1.2e-7 and compiles fullgraph with zero
    graph breaks). The KEY-PADDING mask rides the same tensor as a large negative addend, so
    bias=mask-only reproduces the stock masked layer's math (pinned by
    `edge_bias_test.py::test_layer_matches_stock_transformer_layer`). State_dict keys differ from
    `nn.TransformerEncoderLayer` (`in_proj.*` vs `self_attn.in_proj_*`) — part of the v55
    unconditional break. Its FFN position is `TrunkRound.ffn` (`trunk_kffn`: the shared FFN, or
    `--trunk-ffn-by-kind on`'s per-kind experts)."""

    def __init__(self, d_model: int = D_MODEL, n_heads: int = TRANSFORMER_N_HEADS,
                 ffn_dim: int = TRANSFORMER_FFN_DIM):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.in_proj = torch.nn.Linear(d_model, 3 * d_model)
        self.out_proj = torch.nn.Linear(d_model, d_model)
        self.linear1 = torch.nn.Linear(d_model, ffn_dim)
        self.linear2 = torch.nn.Linear(ffn_dim, d_model)
        self.norm1 = torch.nn.LayerNorm(d_model)
        self.norm2 = torch.nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x [B, n, d_model]; `bias` [B, H, n, n] additive per-pair per-head attention-logit bias
        (already carrying the key-padding addend), or None. Returns the refined [B, n, d_model]."""
        B, n, d = x.shape
        qkv = self.in_proj(x).reshape(B, n, 3, self.n_heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))            # each [B,H,n,hd]
        # gen3_dense_attn_bias_v1 (F-ST-8): pin the bias row-major — Inductor may otherwise hand CUDA's
        # efficient kernel a head-innermost layout when n % 8 == 0 (`dense_attn_bias`'s docstring).
        attn = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=None if bias is None else dense_attn_bias(bias))
        x = self.norm1(x + self.out_proj(attn.transpose(1, 2).reshape(B, n, d)))
        return self.norm2(x + self.ffn(x))  # type: ignore[no-any-return]


# The key-padding addend on the attention logits. Large-negative-finite rather than -inf: a -inf
# row×col combination under compile/half precision breeds NaN; -1e9 underflows the softmax to
# exactly 0 attention weight at these magnitudes, which is all masking needs.
_KEY_PAD_NEG = -1e9

# Edge-cell widths (the op owns the cell CONTENT — see DamageOperator.pairwise_{outgoing,incoming,
# bench_outgoing} + the status kernels' per_pair branches; these mirror those methods' last dims and
# are pinned against them in edge_bias_test.py).
_EDGE_D1_CELL = 6   # [low, high, crit, pko, type_mult, revealed] per (our move k, opp mon d)
_EDGE_D2_CELL = 4   # [best_high, best_pko, p_outspeed, alive] per (our mon i, opp ACTIVE)
_EDGE_D3_CELL = 5   # [high, pko, eff, is_phys, w] per (their believed move c, our mon i)
_EDGE_S1_CELL = 2   # [land, land·immob] per (our status move k, opp mon d)
_EDGE_S3_CELL = 3   # [land, land·immob, w] per (their believed status move c, our mon i)
_EDGE_V_CELL = 3    # [p_outspeed, both_alive, revealed_j] per (our mon i, opp mon j)
_EDGE_D4_CELL = 4   # [phys_high, spec_high, phys_pko, spec_pko] per (our mon i, opp BENCH mon j)
_EDGE_T_CELL = 2    # [P(i traps j), P(j traps i)] per (our mon i, opp mon j)
_EDGE_X_CELL = 4    # [entry_chip, pursuit_p, pursuit_eff, grounded] per (mon, GLOBAL seat)
_EDGE_G_CELL = 4    # [leftovers, weather_chip, status_tick, leech] per (mon, GLOBAL seat) — signed
_EDGE_C4_CELL = 4   # [is_protect, p_success, net_ours, net_theirs] per (E3 seat, GLOBAL seat)
_EDGE_C1_CELL = 7   # [is_boost, d_best_high, d_best_pko, d_outspeed, hp_cost, d_in_high, d_in_pko]
                    # per (E3 setup-move seat, opp mon) — outgoing (C1, incl. Belly Drum's
                    # half-max-HP price) ⊕ incoming (C1b) consequence deltas
_EDGE_C3_CELL = 3   # [is_recovery, d_in_pko, rest_sleep_turns] per (E3 recovery seat, opp mon) —
                    # the heal-vs-KO flip + Rest's DETERMINISTIC self-sleep cost (2 turns; 1 EB)
_EDGE_C2_CELL = 7   # [is_status, land, d_their_outspeed, d_in_phys_high, d_sched, d_in_all_slp,
                    # e_slp_free_turns] per (E3 status seat, opp mon) — the post-landing
                    # consequence world behind S1 (incl. the sleep-tempo + true-toxic-tick facts)
_EDGE_C5_CELL = 4   # [is_bp, d_best_high, d_best_pko, d_outspeed] per (E3 Baton-Pass seat, OUR
                    # mon) — the receiver's offense inheriting the active's stages (the first
                    # family on the (E3, our-mon) route)
_EDGE_R_CELL = 3    # [is_actor, is_target, is_rel] per (event seat e, mon token m) — Tier H-C ENTITY
                    # REFERENCE edges (gen3_event_ref_edges_v1, design_history_entity.md §3 H-C):
                    # a STRUCTURAL identity, not a computed quantity — event e's recorded
                    # actor/target IS mon m (species-num equality, SIDE-GATED so a mirror match
                    # across teams cannot false-link; species↔slot is battle-stable). This is
                    # what turns the two critical queries into single attention hops: mon j
                    # attends over the event seats whose target-edge points at j ("what did they
                    # click into this mon"), and a switch-in event's actor-edge names the
                    # arriving mon ("whom did they switch into"). Requires history_events (the
                    # seats are the rows). Events referencing FAINTED mons: the mon KEY is
                    # masked in attention, so the mon→event direction survives while the
                    # event→fainted-mon hop is inert — the token's species content covers it
                    # (the design's accepted v1 nuance).
_EDGE_H_CELL = 5    # [switch_ins, attacks, status_clicks, shared_field_turns, pairing_recency]
                    # per (our mon j, opp mon i) — Tier H-A2 pair-history TENDENCY counts
                    # (gen3_pair_history_v1): folded CPU-side from PUBLIC events by the
                    # EpisodeTracker, log-saturated, delivered from the obs block (an obs-fed
                    # family — the one family whose cell the GPU cannot recompute, since it IS
                    # compiled battle history). A ratio delivery is CORRECT here: tendencies are
                    # relative ("Blissey more than Skarmory"), unlike damage magnitudes.

_EDGE_FAMILIES = {"d1": _EDGE_D1_CELL, "d2": _EDGE_D2_CELL, "d3": _EDGE_D3_CELL,
                  "d4": _EDGE_D4_CELL, "s1": _EDGE_S1_CELL, "s3": _EDGE_S3_CELL,
                  "v": _EDGE_V_CELL, "t": _EDGE_T_CELL, "x": _EDGE_X_CELL,
                  "g": _EDGE_G_CELL, "c4": _EDGE_C4_CELL, "c1": _EDGE_C1_CELL,
                  "c3": _EDGE_C3_CELL, "c2": _EDGE_C2_CELL, "c5": _EDGE_C5_CELL,
                  "h": _EDGE_H_CELL, "r": _EDGE_R_CELL}


#: How `EdgeBias.forward` delivers the families into the dense bias (`gen3_edge_bias_assembly_v1`, T42).
#: ``slices`` (the default, and what every state-dict build gets): one read-modify-write slice assignment per
#: family and direction. ``blocks``: the same sums, in the same order, assembled by `assemble_blocks`.
EDGE_BIAS_ASSEMBLIES: Tuple[str, ...] = ("slices", "blocks")

_BlockWrite = Tuple[slice, slice, torch.Tensor]


def assemble_blocks(bias: torch.Tensor, writes: "List[_BlockWrite]") -> torch.Tensor:
    """``bias`` [B, H, n, n] with every ``(rows, cols, m)`` of ``writes`` added at its block, as ONE
    concatenation instead of one in-place slice assignment per write (`gen3_edge_bias_assembly_v1`).

    WHY. ``bias[:, :, rows, cols] = bias[:, :, rows, cols] + m`` is cheap forward (it touches the slice) but its
    backward is a `CopySlices` node that clones the WHOLE ``[B, H, n, n]`` gradient: about 40 full-size copies per
    micro-batch at production's 17 families (24 % of the CPU update's profiled time,
    `designs/endstate/design_compute_efficiency.md` §1.2). Here the tokens are cut into row bands and column
    pieces at the writes' own boundaries; a piece is ``base_piece + m_1 + m_2 ...`` over the writes that cover it,
    IN THE ORDER GIVEN, and the pieces are joined with `torch.cat`, whose backward hands each piece its slice of
    the gradient and copies nothing full-size.

    EQUALITY. Each element is the same chain of fp32 additions the slice writes perform, in the same order, so the
    result and every gradient are BIT-IDENTICAL to the slice path in eager mode (`edge_bias_assembly_test.py`); a
    compiled graph may reassociate. Slices must be plain ``start:stop`` ranges (they are static Python ints, so
    the function is a static-shape program)."""
    n_r, n_c = int(bias.shape[-2]), int(bias.shape[-1])
    norm: "List[_BlockWrite]" = []
    for rows, cols, m in writes:
        if rows.step not in (None, 1) or cols.step not in (None, 1) or None in (rows.start, rows.stop,
                                                                                  cols.start, cols.stop):
            raise ValueError(f"assemble_blocks needs plain start:stop slices, got {rows} x {cols}")
        if not (0 <= rows.start < rows.stop <= n_r and 0 <= cols.start < cols.stop <= n_c):
            raise ValueError(f"block {rows} x {cols} is outside the [{n_r}, {n_c}] bias")
        shape = (rows.stop - rows.start, cols.stop - cols.start)
        if tuple(m.shape[-2:]) != shape:        # a write the slice path would have broadcast
            m = m.expand(*m.shape[:-2], *shape)
        norm.append((rows, cols, m))
    row_cuts = sorted({0, n_r} | {b for r, _c, _m in norm for b in (r.start, r.stop)})
    bands: List[torch.Tensor] = []
    for r0, r1 in zip(row_cuts[:-1], row_cuts[1:]):
        live = [w for w in norm if w[0].start <= r0 and r1 <= w[0].stop]
        if not live:
            bands.append(bias[:, :, r0:r1, :])
            continue
        col_cuts = sorted({0, n_c} | {b for _r, c, _m in live for b in (c.start, c.stop)})
        pieces: List[torch.Tensor] = []
        for c0, c1 in zip(col_cuts[:-1], col_cuts[1:]):
            cell = bias[:, :, r0:r1, c0:c1]
            for r, c, m in live:
                if c.start <= c0 and c1 <= c.stop:
                    cell = cell + m[..., r0 - r.start:r1 - r.start, c0 - c.start:c1 - c.start]
            if cell.dtype != bias.dtype:        # the slice path stores into `bias`, i.e. at its dtype
                cell = cell.to(bias.dtype)
            pieces.append(cell)
        bands.append(torch.cat(pieces, dim=3))
    return torch.cat(bands, dim=2)


class EdgeBias(torch.nn.Module):
    """gen3_edge_bias_trunk_v1 (v55): computed physics as per-pair per-head attention-logit BIASES.

    Stage 2's first slice — the D (damage) family, both quadrants that already have validated
    kernels AND both endpoints seated in the trunk (the v54 move seats made this possible):
      * **D1 outgoing** — our active's move k → their mon d: `DamageOperator.pairwise_outgoing`
        (the v34 `_outgoing_matrix` physics, request-ordered == E3 seat order), written at the
        (E3 seat k, their-mon seat d) pair and its transpose.
      * **D3 incoming** — their believed move c → our mon i: `DamageOperator.pairwise_incoming`
        (the pre-collapse `_incoming_rolls` physics, the SAME detached candidate selection the E4
        seats used — seat c and bias row c always name the same move), written at the
        (E4 seat c, our-mon seat i) pair and its transpose.

    Each family maps its cell through a ZERO-INIT `Linear(cell → 2·n_heads)` (one head-set per
    direction, since "how much the move seat attends to the defender" and the reverse are
    different questions) — so at init every bias is exactly 0 and the trunk is byte-identical to
    the family-off forward (the `prefuse_proj` identity-at-init convention; auto-protected by
    `restore_identity_init`'s observation capture). All seat blocks are CONTIGUOUS index ranges
    (mons [0:6]/[6:12], E3 [20:24], E4 [24:24+K]), so delivery is plain slice assignment — no
    scatter, compile-friendly.

    The op head-concat is NOT deleted here: per the deprecation playbook (and the K9/K10 trunk-null
    history) the edge home is built first; deletion waits on the per-family bias-ablation audit."""

    # One per _EDGE_FAMILIES key, assigned by setattr in __init__ (None when the family is off).
    d1_map: Optional[torch.nn.Linear]
    d2_map: Optional[torch.nn.Linear]
    d3_map: Optional[torch.nn.Linear]
    d4_map: Optional[torch.nn.Linear]
    s1_map: Optional[torch.nn.Linear]
    s3_map: Optional[torch.nn.Linear]
    v_map: Optional[torch.nn.Linear]
    t_map: Optional[torch.nn.Linear]
    x_map: Optional[torch.nn.Linear]
    g_map: Optional[torch.nn.Linear]
    c4_map: Optional[torch.nn.Linear]
    c1_map: Optional[torch.nn.Linear]
    c3_map: Optional[torch.nn.Linear]
    c2_map: Optional[torch.nn.Linear]
    c5_map: Optional[torch.nn.Linear]
    h_map: Optional[torch.nn.Linear]
    r_map: Optional[torch.nn.Linear]

    def __init__(self, families: str):
        super().__init__()
        fams = set() if families in ("", "off") else set(families.split(","))
        if families == "d":
            fams = {"d1", "d3"}   # FROZEN alias (the first-slice pair) — new families are explicit-only,
                                  # so a saved "d" config never silently grows maps under newer code.
        unknown = fams - set(_EDGE_FAMILIES)
        if unknown:
            raise ValueError(f"edge_bias_families: unknown families {sorted(unknown)} "
                             f"(valid: 'off', 'd' [= d1,d3], or a comma list of {sorted(_EDGE_FAMILIES)})")
        self.families = fams
        # One zero-init Linear(cell -> 2·n_heads) per enabled family (a head-set per direction).
        for fam, cell in _EDGE_FAMILIES.items():
            lin = None
            if fam in fams:
                lin = torch.nn.Linear(cell, 2 * TRANSFORMER_N_HEADS)
                torch.nn.init.zeros_(lin.weight)
                torch.nn.init.zeros_(lin.bias)
            setattr(self, f"{fam}_map", lin)

    #: `EDGE_BIAS_ASSEMBLIES`. A plain attribute, not a buffer: the state dict is unchanged, and a policy built from
    #: a state dict (T2, eval, every snapshot) is ``slices``. `edge_bias_assembly.set_assembly` sets the learner's.
    assembly: str = "slices"

    def _write_block(self, bias: torch.Tensor, m: torch.Tensor,
                     rows: slice, cols: slice, sink: "Optional[List[_BlockWrite]]" = None) -> None:
        """Add a family's mapped cells at (rows, cols) + the transpose block. `m` [B, R, C, 2H] —
        the first head-set biases row→col attention, the second the reverse direction. With a ``sink``
        (`assembly == "blocks"`) the two writes are QUEUED for `assemble_blocks`, in this order."""
        H = TRANSFORMER_N_HEADS
        m = m.permute(0, 3, 1, 2)                                              # [B,2H,R,C]
        if sink is not None:
            sink.append((rows, cols, m[:, :H]))
            sink.append((cols, rows, m[:, H:].transpose(-1, -2)))
            return
        bias[:, :, rows, cols] = bias[:, :, rows, cols] + m[:, :H]
        bias[:, :, cols, rows] = bias[:, :, cols, rows] + m[:, H:].transpose(-1, -2)

    #: X5 fixed_mass (U3 part 3, F-X5-28): the families whose OTHER_species column is priced — family →
    #: whose seats its OTHER block pairs with ("e3": our move seats; "our": our six mons). C2 / S1 / T / X / G
    #: carry NO OTHER edge yet (their averaged-type / ability reads are a hand-off item): an absent edge
    #: is bias 0 — "no information", never a zero CELL (which the map would turn into its learned bias).
    OTHER_FAMILIES = {"d1": "e3", "c1": "e3", "c3": "e3", "d4": "our", "v": "our"}

    def forward(self, bias: torch.Tensor, base_seats: int,
                cells: "Dict[str, torch.Tensor]",
                opp_active_onehot: Optional[torch.Tensor] = None,
                other_cells: "Optional[Dict[str, torch.Tensor]]" = None,
                other_index: int = -1,
                other_live: Optional[torch.Tensor] = None,
                board_seats: Tuple[int, int, int] = BOARD_SEATS_LEGACY) -> torch.Tensor:
        """Write the enabled families into `bias` [B, H, n, n] (already carrying the key-pad addend).
        `base_seats` = the seat count BEFORE the extra block (E3 starts there); `cells` maps family →
        its per-pair cell tensor (see _EDGE_FAMILIES); `opp_active_onehot` [B,6] locates the opp
        active column for the mon↔mon D2 family. `board_seats` = (OUR SIDE, THEIR SIDE, FIELD)
        (`TeamTransformer.board_seats`): `x` writes each mon to its OWN side's seat, `g` and `c4` to
        FIELD. Legacy's three are all the one GLOBAL seat (byte-identical writes); under
        `--token-encoding static` they are seats 12 / 13 / 14 (gen3_static_board_v1). Returns `bias`."""
        H = TRANSFORMER_N_HEADS
        if self.assembly not in EDGE_BIAS_ASSEMBLIES:
            raise ValueError(f"EdgeBias.assembly must be one of {EDGE_BIAS_ASSEMBLIES}, got {self.assembly!r}")
        # gen3_edge_bias_assembly_v1: None = today's in-place slice writes; a list = the same writes queued in
        # the same order and delivered once by `assemble_blocks` at the end.
        sink: "Optional[List[_BlockWrite]]" = [] if self.assembly == "blocks" else None
        s_our, s_opp, s_field = board_seats
        e3, e4 = base_seats, base_seats + 4
        our = slice(0, TEAM_SIZE)
        opp = slice(TEAM_SIZE, 2 * TEAM_SIZE)
        if self.d1_map is not None and cells.get("d1") is not None:
            self._write_block(bias, self.d1_map(cells["d1"]), slice(e3, e3 + 4), opp, sink=sink)
        if self.s1_map is not None and cells.get("s1") is not None:
            self._write_block(bias, self.s1_map(cells["s1"]), slice(e3, e3 + 4), opp, sink=sink)
        if self.c1_map is not None and cells.get("c1") is not None:
            # C1 rides the same (E3 seat, opp-mon) route as D1/S1 — a setup-move seat's edge to
            # mon j carries the post-boost CONSEQUENCE deltas instead of this-turn damage.
            self._write_block(bias, self.c1_map(cells["c1"]), slice(e3, e3 + 4), opp, sink=sink)
        if self.c3_map is not None and cells.get("c3") is not None:
            # C3: a recovery seat's edge to mon j carries the heal-vs-their-KO flip.
            self._write_block(bias, self.c3_map(cells["c3"]), slice(e3, e3 + 4), opp, sink=sink)
        if self.c2_map is not None and cells.get("c2") is not None:
            # C2: a status seat's edge to mon j carries what LANDING would do (behind S1's land).
            self._write_block(bias, self.c2_map(cells["c2"]), slice(e3, e3 + 4), opp, sink=sink)
        if self.c5_map is not None and cells.get("c5") is not None:
            # C5: the Baton-Pass seat's edge to OUR mon j — the receiver axis (the first family
            # on the (E3, our-mon) route; the transpose head-set answers "who wants the pass").
            self._write_block(bias, self.c5_map(cells["c5"]), slice(e3, e3 + 4), our, sink=sink)
        if self.d3_map is not None and cells.get("d3") is not None:
            K = cells["d3"].shape[1]
            self._write_block(bias, self.d3_map(cells["d3"]), slice(e4, e4 + K), our, sink=sink)
        if self.s3_map is not None and cells.get("s3") is not None:
            K = cells["s3"].shape[1]
            self._write_block(bias, self.s3_map(cells["s3"]), slice(e4, e4 + K), our, sink=sink)
        if self.d4_map is not None and cells.get("d4") is not None:
            # D4 is the full mon↔mon block too (the active column arrives pre-zeroed by the kernel).
            self._write_block(bias, self.d4_map(cells["d4"]), our, opp, sink=sink)
        if self.c4_map is not None and cells.get("c4") is not None:
            # C4 connects the Protect-family E3 seats to the GLOBAL seat (FIELD under static).
            self._write_block(bias, self.c4_map(cells["c4"][:, :, None, :]),
                              slice(base_seats, base_seats + 4), slice(s_field, s_field + 1), sink=sink)
        if self.r_map is not None and cells.get("r") is not None:
            # R (Tier H-C): event-seat reference edges to the 12 live mon tokens. CONTRACT: the
            # event seats are the LAST N tokens (EventSeats joins the extra seam last — the
            # position-stable append; a family between them and the end would break this slice).
            n_tok = bias.shape[-1]
            N = cells["r"].shape[1]
            self._write_block(bias, self.r_map(cells["r"]),
                              slice(n_tok - N, n_tok), slice(0, 2 * TEAM_SIZE), sink=sink)
        if self.g_map is not None and cells.get("g") is not None:
            # G rides the (mon, GLOBAL seat) route — schedule facts are board-level (FIELD under
            # static: the end-of-turn residual is a field phase).
            g_our, g_opp = cells["g"]
            self._write_block(bias, self.g_map(g_our[:, :, None, :]), our, slice(s_field, s_field + 1), sink=sink)
            self._write_block(bias, self.g_map(g_opp[:, :, None, :]), opp, slice(s_field, s_field + 1), sink=sink)
        if self.x_map is not None and cells.get("x") is not None:
            # X connects each mon to the GLOBAL seat (index 2·TEAM_SIZE) — under static to its OWN
            # side's token (the Spikes it switches into are that side's): entry/exit costs are
            # board-level facts, composable with every mon token through it.
            x_our, x_opp = cells["x"]
            self._write_block(bias, self.x_map(x_our[:, :, None, :]), our, slice(s_our, s_our + 1), sink=sink)
            self._write_block(bias, self.x_map(x_opp[:, :, None, :]), opp, slice(s_opp, s_opp + 1), sink=sink)
        if self.t_map is not None and cells.get("t") is not None:
            # T is mon↔mon like V (both directions ride the cell's two channels + the two head-sets).
            self._write_block(bias, self.t_map(cells["t"]), our, opp, sink=sink)
        if self.v_map is not None and cells.get("v") is not None:
            # V is the full mon↔mon block — both endpoint sets are static contiguous slices.
            self._write_block(bias, self.v_map(cells["v"]), our, opp, sink=sink)
        if self.h_map is not None and cells.get("h") is not None:
            # H (Tier H-A2) is mon↔mon like V/T — obs-fed pair-history tendencies; the two
            # head-sets let "j reads i's habits" and "i pressures j" bias independently.
            self._write_block(bias, self.h_map(cells["h"]), our, opp, sink=sink)
        if self.d2_map is not None and cells.get("d2") is not None:
            # D2 is mon↔mon with a BATCH-VARYING column (the opp ACTIVE slot) — deliver via the
            # one-hot outer product instead of a static slice.
            assert opp_active_onehot is not None
            m = self.d2_map(cells["d2"])                                       # [B,6,2H]
            m = m.permute(0, 2, 1)                                             # [B,2H,6]
            oh = opp_active_onehot[:, None, None, :]                           # [B,1,1,6] broadcast
            if sink is not None:
                sink.append((our, opp, m[:, :H, :, None] * oh))
                sink.append((opp, our, (m[:, H:, :, None] * oh).transpose(-1, -2)))
            else:
                bias[:, :, our, opp] = bias[:, :, our, opp] + m[:, :H, :, None] * oh
                bias[:, :, opp, our] = bias[:, :, opp, our] + (m[:, H:, :, None] * oh).transpose(-1, -2)
        if other_cells:
            # X5 fixed_mass (U3 part 3): OTHER_species' column — the SAME family map applied to OTHER's
            # tail-averaged cells, written at (the family's seats, the OTHER seat) + its transpose; zero
            # where OTHER is masked (structural, `other_live`).
            assert other_index >= 0 and other_live is not None
            live = other_live.to(bias.dtype)[:, None, None, None]
            oc = slice(other_index, other_index + 1)
            for fam, side in self.OTHER_FAMILIES.items():
                lin = getattr(self, f"{fam}_map")
                if lin is None or other_cells.get(fam) is None:
                    continue
                rows = slice(e3, e3 + 4) if side == "e3" else our
                self._write_block(bias, lin(other_cells[fam]) * live, rows, oc, sink=sink)
        return assemble_blocks(bias, sink) if sink else bias


class TeamTransformer(torch.nn.Module):
    """Unified transformer over the entity seats: 6 our + 6 their team role tokens +
    1 global, plus (gen3_entity_move_seats_v1) any `extra` entity seats appended after the
    global token (E3 our-move + E4 threat-move seats today). Adds
    token-type embeddings, applies the encoder stack with a
    fainted/seat key-padding mask, returns the two team token blocks + the
    refined extra seats."""

    def __init__(self, layout: Dict[str, Any], token_encoding: str = "legacy",
                 trunk_layers: int = TRANSFORMER_N_LAYERS, trunk_ffn_by_kind: str = "off",
                 trunk_ffn_dim: int = TRANSFORMER_FFN_DIM, d_model: int = D_MODEL):
        super().__init__()
        # gen3_d_model_width_v1: the trunk's width (every token, every round); the base FFN is `ffn_base(d_model)`.
        self.d_model = int(d_model)
        # Runtime-only memory/compute knob (NOT a weight or arch param — never enters
        # model_config.json / the version check). When True, the encoder layers are run
        # under gradient checkpointing during the backward-needing pass, trading one extra
        # forward (on the otherwise-idle GPU) for ~5GB less activation VRAM. Bit-exact:
        # dropout=0.0 and use_reentrant=False make the recompute identical. Toggled per run
        # from --grad-checkpointing via _apply_grad_checkpointing(); a no-op under inference.
        self.grad_checkpointing = False
        # gen3_static_board_v1 (`--token-encoding static`, stage 2): the single GLOBAL token is replaced by
        # three BOARD tokens — OUR SIDE / THEIR SIDE through ONE shared `side_proj` over side-relative
        # content, and FIELD (`board_tokens.py`). The table grows by the three board types. `legacy` builds
        # exactly what it always did, in the same order (byte-identical init).
        self.static_board = token_encoding == "static"
        self.token_type_emb = torch.nn.Embedding(
            NUM_TOKEN_TYPES_STATIC if self.static_board else NUM_TOKEN_TYPES, self.d_model)

        reactive_layout = layout['reactive_layout']
        _board_scalar_dim = reactive_layout['active_req_moves']['offset']
        active_ctx_dim = layout['active_context_dim']
        self._non_matchup_rest_dim = GLOBAL_ENV_DIM + _board_scalar_dim
        # The global token's RAW input width. Kept under static too: X5's δ_θ projects the same raw fields
        # itself (`HypothesisBuilder`), independent of which board token the trunk builds.
        self._global_token_input_dim = 2 * active_ctx_dim + self._non_matchup_rest_dim
        if self.static_board:
            self._board_offsets = board_offsets(layout)
            self.side_proj = torch.nn.Linear(SIDE_DIM, self.d_model)
            self.field_proj = torch.nn.Linear(FIELD_DIM, self.d_model)
        else:
            self.global_proj = torch.nn.Linear(self._global_token_input_dim, self.d_model)

        # gen3_edge_bias_trunk_v1 (v55): the encoder stack is the BIASED clone — same math, same
        # shapes, but attention takes an additive per-pair per-head float bias (the edge-delivery
        # mechanism). The key-padding mask rides the bias tensor as a -1e9 addend, so a mask-only
        # bias reproduces the stock layer's masked attention exactly (test-pinned). Unconditional
        # swap — state_dict keys change → the v55 ARCH_SIGNATURE bump carries it.
        self.transformer_layers = torch.nn.ModuleList(
            BiasedEncoderLayer(self.d_model, TRANSFORMER_N_HEADS, ffn_base(self.d_model))
            for _ in range(TRANSFORMER_N_LAYERS)
        )

        self._our_token_slice = slice(0, TEAM_SIZE)
        self._their_token_slice = slice(TEAM_SIZE, 2 * TEAM_SIZE)
        # team×2 + the board: the one global token (legacy) or OUR SIDE / THEIR SIDE / FIELD (static). Every
        # extra seat (E3 …) starts here, so every consumer reads this rather than a literal.
        self.n_board_tokens = N_BOARD_TOKENS_STATIC if self.static_board else 1
        self._total_tokens = 2 * TEAM_SIZE + self.n_board_tokens
        self.board_seats = BOARD_SEATS_STATIC if self.static_board else BOARD_SEATS_LEGACY
        self.last_global_out: Optional[torch.Tensor] = None   # legacy: [B, D_MODEL]
        self.last_board_out: Optional[torch.Tensor] = None    # static: [B, 3, D_MODEL] (our side, their side, field)
        # gen3_static_recovery_v1 (`--trunk-layers N`, `trunk_depth.py`): N − 2 EXTRA rounds after the two post-LN layers,
        # each a pre-LN residual block whose output projections start at zero (the identity at init, bit for bit), built
        # LAST from a private seed (no global RNG draw). None at the production depth 2: nothing built, byte-identical.
        from agents.model.trunk_depth import build_extra_rounds
        self.trunk_layers = int(trunk_layers)
        self.extra_rounds: Optional[torch.nn.ModuleList] = build_extra_rounds(self.trunk_layers,
                                                                               ffn_by_kind=trunk_ffn_by_kind,
                                                                               d_model=self.d_model)
        # gen3_trunk_ffn_by_kind_v1 (B-KFFN, `trunk_kffn.py`): `on` gives every round its per-kind FFN experts, each
        # round's from its own PRIVATE seed (no global RNG draw; the extra rounds' were built by `build_extra_rounds`);
        # the segment table is set once the extractor's seats exist (`extractor_build`). `off` builds nothing.
        self.trunk_ffn_by_kind = check_kffn_mode(trunk_ffn_by_kind)
        if self.trunk_ffn_by_kind == "on":
            for i, layer in enumerate(self.transformer_layers):
                layer.kind_ffn = build_kind_ffn(i, identity=False, d_model=self.d_model)
        # gen3_trunk_ffn_width_v1 (B-FFNW, `trunk_ffn_width.py`): `trunk_ffn_dim > 256` gives every round (the extra rounds
        # included) a zero-output WIDTH branch, round i's from its own PRIVATE seed (no global RNG draw), built LAST. 256
        # builds nothing (byte-identical). Never beside the per-kind experts.
        from agents.model.trunk_ffn_width import check_ffn_dim, install_branches
        self.trunk_ffn_dim = check_ffn_dim(trunk_ffn_dim, self.d_model)
        if self.trunk_ffn_dim != ffn_base(self.d_model):
            if self.trunk_ffn_by_kind == "on":
                raise ValueError("a trunk_ffn_dim above the base is refused beside trunk_ffn_by_kind='on' (the per-kind experts "
                                 "would have to decide whether to copy the width branch; design_n4_capacity_screen.md "
                                 "§2)")
            install_branches(self, self.trunk_ffn_dim)

    def board_tokens(self, ctx: ExtractorContext, side_extra: Optional[torch.Tensor] = None) -> torch.Tensor:
        """[B, 3, D_MODEL] the static board tokens BEFORE the trunk (OUR SIDE, THEIR SIDE, FIELD), type
        embeddings included. The two sides share `side_proj`; only the type differs. ``side_extra`` [B, 2, D]
        (gen3_obs_facts_v1, `--obs-facts v1`): extra side-relative CONTENT added to the two side tokens (the
        OBS-FACTS block's SIDE-class facts, `ObsFactsInject.side_rows`); None adds nothing."""
        # The three board types are CONSECUTIVE ids (asserted at import), so one on-device arange reads them
        # (no host-built index tensor: an H2D copy per forward would break CUDA-graph capture, M5 T2).
        types = self.token_type_emb(torch.arange(TOKEN_TYPE_OUR_SIDE, TOKEN_TYPE_FIELD + 1, dtype=torch.long,
                                                 device=ctx.device))                        # [3,D]
        side = self.side_proj(side_features(ctx, self._board_offsets)) + types[:2]         # [B,2,D]
        if side_extra is not None:
            side = side + side_extra
        field = self.field_proj(field_features(ctx, self._board_offsets)) + types[2]       # [B,D]
        return torch.cat([side, field.unsqueeze(1)], dim=1)

    def board_rows(self) -> torch.Tensor:
        """[B, n_board_tokens, D_MODEL] the REFINED board token(s) of the last forward (the critic's pool and
        the trunk policy readout read these): the global token as one row (legacy), the three board tokens
        (static)."""
        if self.static_board:
            assert self.last_board_out is not None
            return self.last_board_out
        assert self.last_global_out is not None
        return self.last_global_out.unsqueeze(1)

    def forward(self, role_tokens: torch.Tensor, ctx: ExtractorContext,
                embeddings: Embeddings,
                extra: "Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]" = None,
                edge_bias_fn: "Optional[Callable[[torch.Tensor], torch.Tensor]]" = None,
                key_log_presence: Optional[torch.Tensor] = None,
                board_side_extra: Optional[torch.Tensor] = None,
                ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """`extra` (gen3_entity_move_seats_v1): optional `(tokens [B,n,d_model], types [n] long,
        pad [B,n] bool)` — additional entity seats appended AFTER the global token, so every
        absolute slice (team/history/global) is position-stable.
        The third return is the refined extra seats (None when no extra).

        `edge_bias_fn` (gen3_edge_bias_trunk_v1): optional callable receiving the float attention
        bias [B, H, n, n] ALREADY carrying the key-padding addend, returning it with the edge
        families written in (see `EdgeBias`). The bias is built ONCE and shared by every layer.

        `key_log_presence` (gen3_x5_belief_tokens_v1, X5 only): optional
        [B, n] per-KEY log-presence (`hypothesis_tokens.key_log_presence`) added to every query's
        logit in every head — ToMe's proportional attention, so a hypothesis key at presence π weighs
        as π of a token. A MASKED key keeps exactly its −1e9 addend (its log-presence is not added).
        None (the belief family off) adds nothing."""
        batch_size = ctx.batch_size
        device = ctx.device

        # Token-type embeddings per group.
        our_team_tokens   = role_tokens[:, 0:TEAM_SIZE, :]
        their_team_tokens = role_tokens[:, TEAM_SIZE:2 * TEAM_SIZE, :]

        tt = self.token_type_emb
        our_team_tokens   = our_team_tokens   + tt(torch.full((1,), TOKEN_TYPE_OUR_TEAM,   dtype=torch.long, device=device))
        their_team_tokens = their_team_tokens + tt(torch.full((1,), TOKEN_TYPE_THEIR_TEAM, dtype=torch.long, device=device))
        if self.static_board:
            # gen3_static_board_v1: OUR SIDE / THEIR SIDE / FIELD (side-relative content, one side_proj).
            global_token = self.board_tokens(ctx, side_extra=board_side_extra)
        else:
            if board_side_extra is not None:
                raise ValueError("board_side_extra is the static board's side content; legacy has no side token "
                                 "(the OBS-FACTS block's SIDE facts ride the per-mon tokens there)")
            # Global token — active contexts + non-matchup scalars projected into d_model.
            global_token_input = torch.cat([ctx.our_ctx_raw, ctx.opp_ctx_raw, ctx.non_matchup_rest], dim=1)
            global_token = self.global_proj(global_token_input).unsqueeze(1)
            global_token = global_token + tt(torch.full((1,), TOKEN_TYPE_GLOBAL, dtype=torch.long, device=device))

        tokens = torch.cat([our_team_tokens, their_team_tokens, global_token], dim=1)
        global_pad = torch.zeros(batch_size, self.n_board_tokens, dtype=torch.bool, device=device)
        key_padding_mask = torch.cat([
            ctx.fainted_mask_ours,
            ctx.fainted_mask_opp,
            global_pad,
        ], dim=1)
        if extra is not None:
            extra_tokens, extra_types, extra_pad = extra
            tokens = torch.cat([tokens, extra_tokens + self.token_type_emb(extra_types)], dim=1)
            key_padding_mask = torch.cat([key_padding_mask, extra_pad], dim=1)

        # gen3_edge_bias_trunk_v1: ONE float attention bias [B,H,n,n] carries BOTH the key-padding
        # mask (a -1e9 addend on masked KEYS — softmax weight underflows to exactly 0, matching the
        # stock masked layer's math) AND, when `edge_bias_fn` is given, the computed edge families.
        # Built once, shared by every layer (the edges are pre-attention facts, constant per forward).
        n_tok = tokens.shape[1]
        attn_bias = (key_padding_mask[:, None, None, :].to(tokens.dtype) * _KEY_PAD_NEG).expand(
            batch_size, TRANSFORMER_N_HEADS, n_tok, n_tok).contiguous()
        if key_log_presence is not None:
            lp = torch.where(key_padding_mask, torch.zeros_like(key_log_presence), key_log_presence)
            attn_bias = attn_bias + lp[:, None, None, :].to(attn_bias.dtype)
        if edge_bias_fn is not None:
            attn_bias = edge_bias_fn(attn_bias)

        # Gradient checkpointing only helps when a graph is being built for backward
        # (the PPO update); under inference's no_grad it would be pure overhead, so gate on
        # torch.is_grad_enabled(). use_reentrant=False is the correct variant here (handles
        # non-grad inputs + autocast/RNG state); with dropout=0 the recompute is bit-exact.
        use_ckpt = self.grad_checkpointing and torch.is_grad_enabled()
        for layer in self.transformer_layers:
            if use_ckpt:
                tokens = checkpoint(
                    lambda t, _layer=layer: _layer(t, bias=attn_bias),
                    tokens,
                    use_reentrant=False,
                )
            else:
                tokens = layer(tokens, bias=attn_bias)
        # gen3_static_recovery_v1 (`--trunk-layers N > 2`): the extra identity-init rounds, after the post-LN stack,
        # on the SAME shared bias. None (production) runs nothing.
        if self.extra_rounds is not None:
            for extra_round in self.extra_rounds:
                if use_ckpt:
                    tokens = checkpoint(
                        lambda t, _layer=extra_round: _layer(t, bias=attn_bias),
                        tokens,
                        use_reentrant=False,
                    )
                else:
                    tokens = extra_round(tokens, bias=attn_bias)

        our_team_out   = tokens[:, self._our_token_slice, :]
        their_team_out = tokens[:, self._their_token_slice, :]
        # gen3_unified_value_readout_v2: the REFINED global token, stashed as a side output
        # (the full entity pool reads it as a row; nothing else consumes the stash, so plain
        # attribute assignment keeps the return contract untouched).
        if self.static_board:
            self.last_board_out = tokens[:, 2 * TEAM_SIZE:self._total_tokens, :]
        else:
            self.last_global_out = tokens[:, self._total_tokens - 1, :]
        extra_out = tokens[:, self._total_tokens:, :] if extra is not None else None
        return our_team_out, their_team_out, extra_out


def _event_reference_cells(event_window: torch.Tensor,
                           species_ids: torch.Tensor) -> torch.Tensor:
    """Tier H-C (`_EDGE_R_CELL`): the [B, N, 12, 3] `[is_actor, is_target, is_rel]` reference cells.

    Species-num equality between an event row's actor/target/REL columns and the 12 mon slots,
    SIDE-GATED — the actor lives on the event's own side, the target on the opposite side, and the
    REL mon (gen3_event_record_v2, E12: the mon a switch-in replaced, the mon that denied an action,
    an item transfer's partner, an attack faint's KOer) on the side its own REL_SIDE column names —
    so a mirror species on the other team can never false-link. PAD rows (valid=0) contribute
    nothing. Pure (no parameters) so the identity is testable without a forward."""
    ev = event_window
    C = EVENT_COL                  # PLAIN ints — an IntEnum member breaks torch.fx code-gen
    sm = species_ids.float()[:, None, :]                                       # [B,1,12]
    # Built ON the event window's device: the old CPU-built `.to(ev.device)` was an H2D copy on
    # every forward — the one host sync left in the compiled graph, which made it uncapturable as a
    # CUDA graph (M5 T2, measured 2026-09-29). Same values, so eager is bit-identical.
    ss = torch.cat([torch.ones(TEAM_SIZE, device=ev.device),
                    -torch.ones(TEAM_SIZE, device=ev.device)])[None, None, :]   # [1,1,12]
    valid = (ev[:, :, C.VALID] > 0.5)[:, :, None]
    actor = ev[:, :, C.ACTOR_SPECIES:C.ACTOR_SPECIES + 1]
    tgt = ev[:, :, C.TARGET_SPECIES:C.TARGET_SPECIES + 1]
    eside = ev[:, :, C.ACTOR_SIDE:C.ACTOR_SIDE + 1]
    is_actor = (actor == sm) & (actor > 0) & (eside == ss) & valid             # [B,N,12]
    is_target = (tgt == sm) & (tgt > 0) & (-eside == ss) & valid
    rel = ev[:, :, C.REL_SPECIES:C.REL_SPECIES + 1]
    rside = ev[:, :, C.REL_SIDE:C.REL_SIDE + 1]
    is_rel = (rel == sm) & (rel > 0) & (rside == ss) & valid
    return torch.stack([is_actor.float(), is_target.float(), is_rel.float()], dim=-1)


class EventSeats(torch.nn.Module):
    """gen3_event_window_v1 (Tier H-B, design_history_entity.md §3 H-B) — the CONSUMER of the
    obs event-window block: the last-N event records become N extra TRUNK SEATS, appended
    through the `extra` seam AFTER the E3/E4/E5 seats (position-stable — every front-indexed
    seat slice keeps its meaning). "The sequential residue becomes queryable": a mon token can
    attend over what happened, in order, with time as CONTENT (the log-saturated recency
    scalar), never as a lag-indexed weight.

    Per record: the type id and status id go through OWN small embeddings; actor/target
    species and the move id go through the SHARED tables (one representation everywhere —
    the design's move-latent rule, satisfied with the embedding the E3 seats also start
    from); the 12 outcome/time scalars ride raw. One Linear projects the concat to d_model
    (the per-type-projection budget deferred until the usage audit says the types need to
    diverge). Seats take TOKEN_TYPE_HISTORY (the E5 precedent: no token-type table growth,
    so the flag stays state_dict-minimal) plus a learned event_marker distinguishing them
    from the TurnDelta frames they will eventually replace. PAD rows (valid=0) are
    key-masked. OFF builds nothing — byte-identical baseline."""

    _KIND_EMB = 16
    _STATUS_EMB = 8
    _STATUS_ROWS = 8         # the column-15 table WIDTH (>= N_EVENT_STATUS; asserted below)
    _CANT_EMB = 6
    _FAINT_EMB = 5
    _ITEMTR_EMB = 4
    # gen3_event_record_v2 (E12): the entry reason, the denial reason and the boost stat.
    _ENTRY_EMB = 4
    _DENIAL_EMB = 3
    _STAT_EMB = 4
    # side + [mag, hit, miss, fail, crit, eff×4, we_first] + ago + forced + rel_side + layers +
    # pursuit_switch. Cross-checked against the `EventCol` map by
    # feature_coverage/failed_protect_feature_test, which classifies every column as an embedded
    # id / a raw scalar / the pad flag and demands the counts agree.
    _N_SCALARS = 16

    def __init__(self, layout: Dict[str, Any], d_model: int = D_MODEL):
        super().__init__()
        from agents.observation.constants import N_EVENT_STATUS, N_EVENT_TYPES
        from agents.observation.gen3_effects import CANT_DIM_LIVE
        from agents.observation.constants import N_ITEM_TRANSITIONS
        from agents.battle.faint_causes import FAINT_CAUSE_DIM_LIVE
        from agents.observation.constants import N_DENIAL, N_ENTRY, N_EVENT_STAT
        self.n = layout['event_window_n']
        self.kind_emb = torch.nn.Embedding(N_EVENT_TYPES, self._KIND_EMB)
        # `_STATUS_ROWS` is a WIDTH (a weight shape, so it is frozen); `N_EVENT_STATUS` is the
        # live PRODUCER vocabulary. Keeping them apart, with the assert between, is the
        # clamp-sweep contract: gen-3's status set is closed at six so the two spare rows are a
        # deliberate no-op safety net, but growing the vocabulary past the table must FAIL here
        # rather than clamp a new id onto `tox` (the `cant_emb`/`damp` misread, where an
        # out-of-range id acquires a specific WRONG meaning instead of erroring).
        assert N_EVENT_STATUS <= self._STATUS_ROWS, (
            f"the H-B status vocabulary grew to {N_EVENT_STATUS} ids but EventSeats' table has "
            f"{self._STATUS_ROWS} rows — widen `_STATUS_ROWS` (a retrain-class weight-shape "
            "change) rather than letting the forward clamp the new id onto the last row.")
        self.status_emb = torch.nn.Embedding(self._STATUS_ROWS, self._STATUS_EMB)
        # gen3_frame_deletion_v1: the cant reason (col 19), 0 = not a CANT row. Sized from
        # CANT_DIM_**LIVE**, not CANT_DIM — the archive vocabulary is frozen at 12 to keep
        # TURN_DELTA_DIM at 159 for the prober, while the live one grew to 13 with `damp`
        # (gen3_damp_cant_v1). Sizing from the frozen number would have clamped damp's id of 13
        # onto 12 = `truant`: a SILENT collision, one blocked Explosion read as loafing.
        self.cant_emb = torch.nn.Embedding(CANT_DIM_LIVE + 1, self._CANT_EMB)
        # gen3_event_semantics_v1: cols 20/21. Both sized +1 from the SAME vocabularies the
        # encoder writes ids from (FAINT_CAUSE_VOCAB / ITEM_TR_*), so extending either widens
        # both sides at once rather than silently clamping a new id onto an existing row.
        # gen3_event_record_v2: sized from the LIVE faint vocabulary (destinybond / perishsong).
        self.faint_emb = torch.nn.Embedding(FAINT_CAUSE_DIM_LIVE + 1, self._FAINT_EMB)
        self.itemtr_emb = torch.nn.Embedding(N_ITEM_TRANSITIONS, self._ITEMTR_EMB)
        self.entry_emb = torch.nn.Embedding(N_ENTRY, self._ENTRY_EMB)
        self.denial_emb = torch.nn.Embedding(N_DENIAL, self._DENIAL_EMB)
        self.stat_emb = torch.nn.Embedding(N_EVENT_STAT, self._STAT_EMB)
        # three species reads (actor, target, REL) and two move reads (move, CALLER), all through
        # the SHARED tables
        in_dim = (self._KIND_EMB + 3 * layout['species_embedding_dim'] +
                  2 * layout['move_embedding_dim'] + self._STATUS_EMB + self._CANT_EMB +
                  self._FAINT_EMB + self._ITEMTR_EMB + self._ENTRY_EMB + self._DENIAL_EMB +
                  self._STAT_EMB + self._N_SCALARS)
        self.proj = torch.nn.Linear(in_dim, d_model)
        self.norm = torch.nn.LayerNorm(d_model)
        self.event_marker = torch.nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

    def forward(self, ev: torch.Tensor, embeddings: 'Embeddings'
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """ev [B, N, EVENT_TOKEN_DIM] → (seat tokens [B, N, D_MODEL], pad [B, N] bool).

        gen3_event_col_names_v1: every column is named through `EventCol`, the SAME declaration
        `state_encoder` writes from (via the `EVENT_COL` plain-int mirror — see its comment in
        `constants.py`; an IntEnum member cannot survive torch.fx code-gen). Bare literals on
        both sides were a producer/consumer pair related by nothing but a comment."""
        C = EVENT_COL
        kind = ev[:, :, C.TYPE].long().clamp(min=0)
        actor = ev[:, :, C.ACTOR_SPECIES].long().clamp(min=0)
        target = ev[:, :, C.TARGET_SPECIES].long().clamp(min=0)
        move = ev[:, :, C.MOVE].long().clamp(min=0)
        status = ev[:, :, C.STATUS].long().clamp(min=0, max=self.status_emb.num_embeddings - 1)
        cant = ev[:, :, C.CANT].long().clamp(min=0, max=self.cant_emb.num_embeddings - 1)
        faint = ev[:, :, C.FAINT_CAUSE].long().clamp(min=0, max=self.faint_emb.num_embeddings - 1)
        itemtr = ev[:, :, C.ITEM_TRANSITION].long().clamp(
            min=0, max=self.itemtr_emb.num_embeddings - 1)
        rel = ev[:, :, C.REL_SPECIES].long().clamp(min=0)
        caller = ev[:, :, C.CALLER].long().clamp(min=0)
        entry = ev[:, :, C.ENTRY].long().clamp(min=0, max=self.entry_emb.num_embeddings - 1)
        denial = ev[:, :, C.DENIAL].long().clamp(min=0, max=self.denial_emb.num_embeddings - 1)
        stat = ev[:, :, C.STAT].long().clamp(min=0, max=self.stat_emb.num_embeddings - 1)
        # The 16 raw scalars, as five contiguous runs: ACTOR_SIDE; MAGNITUDE..WE_FIRST (which
        # spans the outcome + eff one-hots and CRIT); TURNS_AGO..FORCED_WINDOW; REL_SIDE; LAYERS..PURSUIT_SWITCH. Slicing by named
        # endpoints rather than literals is what makes `_N_SCALARS` checkable against the column
        # map (feature_coverage/failed_protect_feature_test) instead of hand-kept.
        scalars = torch.cat([
            ev[:, :, C.ACTOR_SIDE:C.ACTOR_SIDE + 1],
            ev[:, :, C.MAGNITUDE:C.WE_FIRST + 1],
            ev[:, :, C.TURNS_AGO:C.FORCED_WINDOW + 1],
            ev[:, :, C.REL_SIDE:C.REL_SIDE + 1],
            ev[:, :, C.LAYERS:C.PURSUIT_SWITCH + 1],
        ], dim=-1)
        row = torch.cat([
            self.kind_emb(kind),
            embeddings.species_embedding(actor),
            embeddings.species_embedding(target),
            embeddings.move_embedding(move),
            self.status_emb(status),
            self.cant_emb(cant),
            self.faint_emb(faint),
            self.itemtr_emb(itemtr),
            embeddings.species_embedding(rel),
            embeddings.move_embedding(caller),
            self.entry_emb(entry),
            self.denial_emb(denial),
            self.stat_emb(stat),
            scalars,
        ], dim=-1)
        tokens = self.norm(self.proj(row)) + self.event_marker
        pad = ev[:, :, C.VALID] < 0.5                                # valid=0 ⇒ masked
        return tokens, pad
