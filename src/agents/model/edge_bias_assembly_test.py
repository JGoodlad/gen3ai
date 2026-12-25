"""`--edge-bias-assembly blocks` computes EXACTLY what the slice writes compute (`gen3_edge_bias_assembly_v1`).

Each test names what its revert does:

* `assemble_blocks` against hand-written in-place slice writes on random blocks (repeats on one block, a block
  spanning two others, a transposed pair, a broadcast column, a finite key-pad base that carries a gradient):
  values and every gradient bit for bit. A changed summation order or a dropped write fails it.
* the autograd graph: ``slices`` has one `CopySlices` per write, ``blocks`` has none. Reverting the block path
  to slice writes fails it (that node is the full-size gradient clone the flag exists to remove).
* the K9 learner golden's whole production update (bf16 rounds, every loss, several optimizer steps) and its
  fp32 opt-out, run with ``blocks``: the recorded bytes. Any arithmetic difference in the real network fails it.
* a CPU `fullgraph` compile of ``blocks``: it traces as one static graph and agrees with eager ``slices``.
* the default and the plumbing: ``slices`` unless the run flag says otherwise, the state dict untouched.
"""
from __future__ import annotations

from typing import List, Tuple

import pytest
import torch

from agents.model.edge_bias_assembly import (DEFAULT_ASSEMBLY, apply_run_assembly, assembly_of, set_assembly)
from agents.model.team_transformer import EDGE_BIAS_ASSEMBLIES, EdgeBias, assemble_blocks

_Write = Tuple[slice, slice, torch.Tensor]


def _case(seed: int = 0, batch: int = 3, heads: int = 4, n: int = 23
          ) -> Tuple[torch.Tensor, List[_Write], List[torch.Tensor]]:
    """A base bias like the trunk's (0 on live keys, -1e9 on padded ones, plus a log-presence that needs a
    gradient), writes in every shape the families use, and the graph's leaves (every write's tensor + the
    presence)."""
    g = torch.Generator().manual_seed(seed)
    pad = torch.zeros(batch, n)
    pad[0, 4] = pad[1, 9] = pad[2, n - 1] = 1.0
    presence = (torch.randn(batch, n, generator=g) * 0.5).requires_grad_(True)
    base = (pad[:, None, None, :] * -1e9).expand(batch, heads, n, n).contiguous() + presence[:, None, None, :]
    leaves: List[torch.Tensor] = [presence]

    def m(r: int, c: int) -> torch.Tensor:
        t = torch.randn(batch, heads, r, c, generator=g).requires_grad_(True)
        leaves.append(t)
        return t

    our, opp, e3, ev = slice(0, 6), slice(6, 12), slice(15, 19), slice(n - 4, n)
    writes: List[_Write] = [
        (e3, opp, m(4, 6)), (opp, e3, m(6, 4)),            # a family and its transpose block
        (e3, opp, m(4, 6)), (e3, opp, m(4, 6)),            # two more families on the SAME block (order matters)
        (our, opp, m(6, 6)), (opp, our, m(6, 6)),
        (ev, slice(0, 12), m(4, 12)),                      # one block spanning `our` and `opp` columns (the R family)
        (slice(0, 12), ev, m(12, 4)),
        (our, slice(12, 13), m(6, 1)), (slice(12, 13), our, m(1, 6)),   # a single board column / row
        (e3, slice(13, 14), m(1, 1)),                      # a write the slice path BROADCASTS over its rows
        (our, opp, m(6, 6)),                               # a late write on an earlier block
    ]
    return base, writes, leaves


def _by_slices(base: torch.Tensor, writes: List[_Write]) -> torch.Tensor:
    bias = base.clone()
    for rows, cols, t in writes:
        bias[:, :, rows, cols] = bias[:, :, rows, cols] + t
    return bias


def _node_names(out: torch.Tensor) -> List[str]:
    """The type name of every autograd node behind ``out``. The nodes are KEPT while walking: a node's Python
    wrapper is temporary, so an id-only visited set would see a freed wrapper's id again and stop early."""
    seen: dict = {}
    stack = [out.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or id(fn) in seen:
            continue
        seen[id(fn)] = fn
        stack.extend(nxt for nxt, _ in fn.next_functions)
    return [type(fn).__name__ for fn in seen.values()]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_assemble_blocks_equals_the_slice_writes_bit_for_bit_values_and_gradients(seed):
    base, writes, leaves = _case(seed)
    ref = _by_slices(base, writes)
    got = assemble_blocks(base, writes)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert torch.equal(got, ref), "the assembled bias differs from the slice writes"
    assert not torch.equal(ref, base), "vacuous: the writes changed nothing"
    cot = torch.randn(ref.shape, generator=torch.Generator().manual_seed(100 + seed))
    assert len(leaves) == len(writes) + 1
    g_ref = torch.autograd.grad((ref * cot).sum(), leaves, retain_graph=True)
    g_got = torch.autograd.grad((got * cot).sum(), leaves)
    for i, (a, b) in enumerate(zip(g_ref, g_got)):
        assert torch.equal(a, b), f"gradient of leaf {i} differs between the slice writes and the assembly"
        assert bool((a != 0).any()), f"vacuous: leaf {i} receives no gradient"


def test_the_order_of_writes_on_one_block_is_kept():
    """fp32 addition is not associative: (base + a) + b is what the slice path computes. Values chosen so the
    other order rounds differently."""
    base = torch.full((1, 1, 2, 2), 1.0)
    a = torch.full((1, 1, 1, 1), 1e8)
    b = torch.full((1, 1, 1, 1), -1e8)
    blk = (slice(0, 1), slice(0, 1))
    got = assemble_blocks(base, [(*blk, a), (*blk, b)])
    assert got[0, 0, 0, 0].item() == ((torch.tensor(1.0) + 1e8) - 1e8).item() == 0.0
    assert got[0, 0, 0, 0].item() != (torch.tensor(1.0) + (a + b)).item()
    assert torch.equal(got, _by_slices(base, [(*blk, a), (*blk, b)]))


def test_no_write_returns_the_base_and_a_bad_block_is_refused():
    base, _writes, _leaves = _case()
    assert torch.equal(assemble_blocks(base, []), base)
    t = torch.zeros(3, 4, 2, 2)
    with pytest.raises(ValueError, match="plain start:stop"):
        assemble_blocks(base, [(slice(0, 4, 2), slice(0, 2), t)])
    with pytest.raises(ValueError, match="outside"):
        assemble_blocks(base, [(slice(22, 24), slice(0, 2), t)])


def _edge_inputs(batch: int = 2, n: int = 64, k: int = 6, events: int = 32):
    """An `EdgeBias` with every family on and non-zero maps, and cells of each family's own shape."""
    from agents.model.team_transformer import _EDGE_FAMILIES

    g = torch.Generator().manual_seed(7)
    edge = EdgeBias(",".join(sorted(_EDGE_FAMILIES)))
    for p in edge.parameters():
        with torch.no_grad():
            p.copy_(torch.randn(p.shape, generator=g) * 0.1)

    def cell(*shape: int, fam: str) -> torch.Tensor:
        return torch.randn(batch, *shape, _EDGE_FAMILIES[fam], generator=g)
    cells = {"d1": cell(4, 6, fam="d1"), "s1": cell(4, 6, fam="s1"), "c1": cell(4, 6, fam="c1"),
             "c3": cell(4, 6, fam="c3"), "c2": cell(4, 6, fam="c2"), "c5": cell(4, 6, fam="c5"),
             "d3": cell(k, 6, fam="d3"), "s3": cell(k, 6, fam="s3"), "d4": cell(6, 6, fam="d4"),
             "c4": cell(4, fam="c4"), "r": cell(events, 12, fam="r"),
             "g": (cell(6, fam="g"), cell(6, fam="g")), "x": (cell(6, fam="x"), cell(6, fam="x")),
             "t": cell(6, 6, fam="t"), "v": cell(6, 6, fam="v"), "h": cell(6, 6, fam="h"), "d2": cell(6, fam="d2")}
    other = {f: (cell(4, 1, fam=f) if side == "e3" else cell(6, 1, fam=f)) for f, side in EdgeBias.OTHER_FAMILIES.items()}
    onehot = torch.zeros(batch, 6)
    onehot[torch.arange(batch), torch.arange(batch) % 6] = 1.0
    live = torch.tensor([True, False][:batch])
    pad = torch.zeros(batch, n)
    pad[0, 3] = 1.0
    base = (pad[:, None, None, :] * -1e9).expand(batch, 4, n, n).contiguous()
    kw = dict(base_seats=15, cells=cells, opp_active_onehot=onehot, other_cells=other, other_index=31,
              other_live=live, board_seats=(12, 13, 14))
    return edge, base, kw


def test_edge_bias_forward_is_bit_identical_under_both_assemblies_with_every_family_on():
    edge, base, kw = _edge_inputs()
    outs, grads = {}, {}
    cot = torch.randn(base.shape, generator=torch.Generator().manual_seed(3))
    for mode in EDGE_BIAS_ASSEMBLIES:
        edge.assembly = mode
        edge.zero_grad()
        out = edge(base.clone(), **kw)
        (out * cot).sum().backward()
        outs[mode] = out.detach().clone()
        grads[mode] = {n: p.grad.clone() for n, p in edge.named_parameters()}
    assert torch.equal(outs["slices"], outs["blocks"])
    assert not torch.equal(outs["slices"], base), "vacuous: no family wrote anything"
    assert set(grads["slices"]) == set(grads["blocks"]) and len(grads["slices"]) == 2 * len(edge.families)
    for name, gs in grads["slices"].items():
        assert torch.equal(gs, grads["blocks"][name]), f"{name}: gradient differs under blocks"
        assert bool((gs != 0).any()), f"vacuous: {name} receives no gradient"


def test_blocks_has_no_copy_slices_node_and_slices_has_one_per_write():
    """`CopySlices` is the backward of an in-place slice assignment: it clones the whole bias gradient. The flag
    exists to remove every one of them from the learner's graph."""
    edge, base, kw = _edge_inputs()
    edge.assembly = "slices"
    n_slices = _node_names(edge(base.clone(), **kw)).count("CopySlices")
    assert n_slices >= 2 * len(edge.families), n_slices
    edge.assembly = "blocks"
    names = _node_names(edge(base.clone(), **kw))
    assert names.count("CopySlices") == 0, "the block assembly still writes a slice in place"
    assert "CatBackward0" in names


def test_the_default_is_slices_and_the_switch_is_not_in_the_state_dict():
    edge, _base, _kw = _edge_inputs()
    assert EdgeBias.assembly == DEFAULT_ASSEMBLY == "slices" and EDGE_BIAS_ASSEMBLIES == ("slices", "blocks")
    host = torch.nn.Sequential(edge, EdgeBias("d1"))
    keys = set(host.state_dict())
    assert assembly_of(host) == "slices"
    assert set_assembly(host, "blocks") == 2 and assembly_of(host) == "blocks"
    assert set(host.state_dict()) == keys and not any("assembly" in k for k in keys)
    host[1].assembly = "slices"
    with pytest.raises(RuntimeError, match="MIXED"):
        assembly_of(host)
    with pytest.raises(ValueError, match="one of"):
        set_assembly(host, "cat")
    assert set_assembly(torch.nn.Linear(2, 2), "blocks") == 0 and assembly_of(torch.nn.Linear(2, 2)) == "slices"
    edge.assembly = "cat"
    with pytest.raises(ValueError, match="EdgeBias.assembly"):
        edge(_base.clone(), **_kw)


def test_the_trainer_flag_defaults_to_today_and_reaches_the_learner_before_the_compile():
    import inspect

    from main.train import model_build
    from main.train.parser import build_parser

    ns = build_parser().parse_args([])
    assert ns.edge_bias_assembly is None, "an untyped launch must not change the learner"
    assert build_parser().parse_args(["--edge-bias-assembly", "blocks"]).edge_bias_assembly == "blocks"
    src = inspect.getsource(model_build.apply_training_hparams)
    assert src.index("apply_run_assembly(model") > src.index("apply_run_precision(model"), \
        "the assembly is set where the precision is: before grad checkpointing and the R1 compile trace the policy"

    class _Model:
        policy = torch.nn.Sequential(EdgeBias("d1"))
    m = _Model()
    assert apply_run_assembly(m, None) == 1 and m.edge_bias_assembly == "slices" and assembly_of(m.policy) == "slices"
    assert apply_run_assembly(m, "blocks") == 1 and m.edge_bias_assembly == "blocks" and assembly_of(m.policy) == "blocks"
    with pytest.raises(ValueError, match="--edge-bias-assembly"):
        apply_run_assembly(m, "cat")


@pytest.mark.slow          # a CPU Inductor compile of the forward and the backward: ~10-30 s beside a live run
def test_blocks_compiles_as_one_static_graph_and_agrees_with_eager_slices():
    """R1 is compiled `fullgraph` with static shapes; the block assembly must trace that way (its cuts are Python
    ints) and its compiled forward and backward must agree with the eager slice writes at fp32 reassociation
    tolerance. A data-dependent branch or a graph break in `assemble_blocks` fails the compile here, on the CPU,
    instead of at a GPU launch's gate."""
    from agents.model.inductor_compile import compile_on

    edge, base, kw = _edge_inputs()
    cot = torch.randn(base.shape, generator=torch.Generator().manual_seed(5))
    edge.assembly = "blocks"
    compiled = compile_on(lambda b: edge(b, **kw), device="cpu", fullgraph=True, dynamic=False)
    out = compiled(base.clone())
    (out * cot).sum().backward()
    got = {n: p.grad.clone() for n, p in edge.named_parameters()}
    edge.assembly = "slices"
    edge.zero_grad()
    ref = edge(base.clone(), **kw)
    (ref * cot).sum().backward()
    live = base > -1e8                                   # a padded key holds -1e9: compare it exactly, not by 1e-5
    assert torch.equal(out[~live].detach(), ref[~live].detach())
    assert float((out[live] - ref[live]).detach().abs().max()) < 1e-5
    for name, p in edge.named_parameters():
        scale = float(p.grad.abs().max())
        assert scale > 0 and float((got[name] - p.grad).abs().max()) <= 1e-4 * scale + 1e-6, name


def test_the_learner_golden_update_is_byte_identical_under_blocks():
    """ONE production update (the K9 golden: bf16 trunk rounds, every production loss, the real labelled rows)
    with the learner's edge bias assembled by blocks reproduces the RECORDED post-update parameter bytes and
    losses."""
    from agents.training import learner_golden as L

    model = L.build_learner()
    edges = [m for m in model.policy.modules() if isinstance(m, EdgeBias)]
    assert len(edges) == 1 and len(edges[0].families) >= 10, "vacuous: the golden's learner has no edge families"
    assert any(bool((p != 0).any()) for p in edges[0].parameters()), "vacuous: every edge map is at its zero init"
    assert set_assembly(model.policy, "blocks") == 1
    diffs, _now = L.check(model)
    assert not diffs, "the production update MOVED under --edge-bias-assembly blocks:\n  " + "\n  ".join(diffs)


def test_the_fp32_opt_out_golden_update_is_byte_identical_under_blocks():
    """The same for the `--trunk-precision fp32` update the golden pins beside the production one."""
    from agents.training import learner_golden as L

    fp32 = L.build_learner(trunk_precision="fp32")
    assert set_assembly(fp32.policy, "blocks") == 1
    diffs32, _ = L.check_fp32(fp32)
    assert not diffs32, "the fp32 opt-out update MOVED under blocks:\n  " + "\n  ".join(diffs32)
