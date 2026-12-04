"""Review microbench for vllm-torchtpu#2665 (exp/ only, never part of a PR).

Surface of `ragged_gather_v2` time over (hidden, out_size, valid fraction,
num_row_subchunks) with the CALLER's window semantics (start=0, end=valid
count; fused_moe_gmm.py passes `[0]` and `group_sizes.sum()`).

Arms, all interleaved in ONE process and ONE profiler capture per cell:
  main  - main's wrapper (rg_main.py = ragged_gather_v2.py @ eb84365101)
  pr    - the PR's wrapper as shipped
  n1..n4 - the PR's wrapper with choose_num_row_subchunks forced to n
Basis: XLA-module device time (one fused op + its pad/slice), plus the
kernel op's own device time from the same capture.

NEXUS_PREFLIGHT=1: host-side checks only (imports, rule tables, plan), no TPU.
"""

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time

sys.path.append("/workspace/dev_nexus/pylib")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import rg_main  # noqa: E402
from vllm_torchtpu.kernels.sparse_core import ragged_gather_v2 as rg  # noqa: E402

B = 512  # v7x base block: 16 lanes x 2 cores x 16 subcores


def cdiv(a, b):
    return -(-a // b)


def old_rule(out):
    return max(1, min(4, cdiv(out, B)))


GRID = []
for h in (2048, 7168):
    for out in (1024, 2048, 2560, 3072, 4096, 4608, 5120, 5632, 6144, 7680,
                8192, 15872):
        GRID.append((h, out, (0.125, 0.2, 0.5, 1.0)))
for out in (1280, 2560, 5120, 7680, 10240, 46080):  # Qwen3.5 topk=10 shapes
    GRID.append((4096, out, (0.125, 0.2, 1.0)))

ARM_NS = (1, 2, 3, 4)


def select_cells(grid, spec):
    want = {}
    for item in spec.split(","):
        parts = item.split(":")
        fr = tuple(float(f) for f in parts[2].split("/")) if len(parts) > 2 else None
        want[(int(parts[0]), int(parts[1]))] = fr
    out = []
    for h, o, fracs in grid:
        if (h, o) in want:
            out.append((h, o, want[(h, o)] or fracs))
    assert len(out) == len(want), (spec, out)
    return out


def preflight():
    expect = {1024: 1, 4096: 1, 4608: 3, 5120: 2, 5632: 1, 6144: 4, 7680: 3,
              8192: 4, 15872: 1, 46080: 3, 10240: 4, 4500: 4}
    for out, n in expect.items():
        got = rg.choose_num_row_subchunks(out, B, generation=7)
        assert got == n, (out, got, n)
    for out in range(1, 20000, 37):
        assert rg.choose_num_row_subchunks(out, B, generation=6) == old_rule(out)
    assert rg_main.ragged_gather_v2.__wrapped__ is not None
    assert rg.ragged_gather_v2.__wrapped__ is not None
    ncells = sum(len(f) for _, _, f in GRID)
    _selftest_attribute()
    _selftest_retry()
    assert select_cells(GRID, "7168:8192:1.0,4096:46080") == [
        (7168, 8192, (1.0,)), (4096, 46080, (0.125, 0.2, 1.0))]
    print(f"preflight OK: {len(GRID)} (hidden,out) cells, {ncells} timed cells, "
          f"{len(GRID) * (2 + len(ARM_NS))} compiles")
    for h, out, _ in GRID:
        print(f"  h={h:5d} out={out:6d} main n={old_rule(out)} "
              f"pr n={rg.choose_num_row_subchunks(out, B, generation=7)}")


_CALLS = []


def make_arms():
    raw_pr = rg.ragged_gather_v2.__wrapped__
    raw_main = rg_main.ragged_gather_v2.__wrapped__

    def arm_main_(x, i, s, e):
        return raw_main(x, i, s, e)

    def arm_pr_(x, i, s, e):
        return raw_pr(x, i, s, e)

    arms = {"main": jax.jit(arm_main_), "pr": jax.jit(arm_pr_)}
    for n in ARM_NS:
        def arm(x, i, s, e, _n=n):
            orig = rg.choose_num_row_subchunks

            def forced(*a, **k):
                _CALLS.append(_n)
                return _n

            rg.choose_num_row_subchunks = forced
            try:
                return raw_pr(x, i, s, e)
            finally:
                rg.choose_num_row_subchunks = orig

        arm.__name__ = arm.__qualname__ = f"arm_n{n}_"
        arms[f"n{n}"] = jax.jit(arm)
    return arms


_MOD_RE = re.compile(r"jit_arm_(main|pr|n[1-4])(?![0-9A-Za-z])")


def module_key(name):
    m = _MOD_RE.search(name)
    return m.group(1) if m else None


def capture(arms, args, k_rounds, trace_dir):
    from nexus_kbench.timing import _dur_ps, _pick_plane_file

    names = list(arms)
    dispatched = []
    with jax.profiler.trace(trace_dir):
        out = None
        for k in range(k_rounds):
            order = names[k % len(names):] + names[:k % len(names)]
            if k % 2:
                order = order[::-1]
            for a in order:
                out = arms[a](*args)
                dispatched.append(a)
        jax.block_until_ready(out)
    data = jax.profiler.ProfileData.from_file(_pick_plane_file(trace_dir))
    plane = data.find_plane_with_name("/device:TPU:0")
    if plane is None:
        raise NoDevicePlane(trace_dir)
    mods, ops = [], []
    for line in plane.lines:
        if line.name == "XLA Modules":
            for e in line.events:
                tag = module_key(e.name)
                if tag:
                    mods.append((e.start_ns, _dur_ps(e) / 1e6, tag))
        elif line.name == "XLA Ops":
            for e in line.events:
                ops.append((e.start_ns, _dur_ps(e) / 1e6, e.name))
    return attribute(mods, ops, dispatched, names, k_rounds)


def attribute(mods, ops, dispatched, names, k_rounds):
    """Assign module spans (start, us, seen_name) and op spans to arms.

    One device, one stream: the k-th arm module span is the k-th dispatch.
    Arms that build an identical program share one executable (and its
    module name), so the name alone cannot attribute a span.
    """
    import bisect

    mods = sorted(mods)
    assert len(mods) == len(dispatched), (len(mods), len(dispatched))
    shared = {}
    for (st, d, seen), a in zip(mods, dispatched):
        shared.setdefault(a, set()).add(seen)
    mods = [(st, d, a) for (st, d, _), a in zip(mods, dispatched)]
    starts = [m[0] for m in mods]
    per = {a: {"module": [], "kernel": [], "other_ops": {}} for a in names}
    kern = {i: 0.0 for i in range(len(mods))}
    for s, d, nm in ops:
        j = bisect.bisect_right(starts, s) - 1
        if j < 0:
            continue
        tag = mods[j][2]
        low = nm.lower()
        if "ragged_gather" in low or "custom-call" in low or "custom_call" in low:
            kern[j] += d
        else:
            key = nm.split(" = ")[0].strip()[:40]
            per[tag]["other_ops"].setdefault(key, []).append(d)
    for j, (_, d, tag) in enumerate(mods):
        per[tag]["module"].append(d)
        per[tag]["kernel"].append(kern[j])
    missing = [a for a in names if len(per[a]["module"]) != k_rounds]
    assert not missing, ("module spans per arm != rounds", missing,
                         {a: len(per[a]["module"]) for a in names})
    for a in names:
        per[a]["executable_of"] = sorted(shared.get(a, ()))
    return per


class NoDevicePlane(RuntimeError):
    """A capture came back without /device:TPU:0 (seen once on a dense cell)."""


def with_retry(fn, tries=3):
    for i in range(tries):
        try:
            return fn()
        except NoDevicePlane as e:
            print(f"  capture without a device plane ({e}); retry {i + 1}",
                  flush=True)
    raise NoDevicePlane(f"{tries} captures without a device plane")


def _capture_in_tmp(arms, args, rounds, out):
    with tempfile.TemporaryDirectory(dir=out) as td:
        return capture(arms, args, rounds, td)


def _selftest_retry():
    # pod failure 20261204-202519-rg2-surface2: h7168 out8192 frac1.0 capture had no plane
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 2:
            raise NoDevicePlane("stub")
        return "ok"

    assert with_retry(flaky) == "ok" and len(calls) == 2
    try:
        with_retry(lambda: (_ for _ in ()).throw(NoDevicePlane("x")), tries=2)
    except NoDevicePlane:
        pass
    else:
        raise AssertionError("with_retry swallowed a persistent failure")


def _selftest_attribute():
    # pod failure 20261204-201134-rg2-surface: n1/n2 reused pr/main executables
    names = ["main", "pr", "n1", "n2"]
    seen = {"main": "main", "pr": "pr", "n1": "pr", "n2": "main"}
    dispatched, mods, ops, t = [], [], [], 0
    for k in range(4):
        order = names[k % 4:] + names[:k % 4]
        for a in (order[::-1] if k % 2 else order):
            dispatched.append(a)
            us = {"main": 10.0, "pr": 5.0, "n1": 5.5, "n2": 9.5}[a]
            mods.append((t, us, seen[a]))
            ops.append((t + 1, us - 1, "sc_ragged_gather_v2"))
            ops.append((t + 2, 0.5, "slice.1 = bf16[] slice()"))
            t += 100
    per = attribute(mods, ops, dispatched, names, 4)
    assert per["n1"]["module"] == [5.5] * 4, per["n1"]
    assert per["n2"]["kernel"] == [8.5] * 4, per["n2"]
    assert per["n1"]["executable_of"] == ["pr"], per["n1"]
    assert list(per["main"]["other_ops"]) == ["slice.1"], per["main"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.environ.get("RESULT_DIR", "/tmp"))
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--captures", type=int, default=2)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", default="",
                   help="cells h:out or h:out:frac/frac, comma-separated")
    a = p.parse_args()
    if os.environ.get("NEXUS_PREFLIGHT") == "1":
        preflight()
        return
    preflight()
    from jax.experimental.pallas import tpu as pltpu
    from nexus_kbench.stats import cv_core

    assert jax.devices()[0].platform == "tpu", jax.devices()
    info = pltpu.get_tpu_info()
    sc = info.sparse_core
    meta = dict(chip=str(info.chip_version), generation=info.generation,
                lanes=sc.num_lanes, sc_cores=sc.num_cores,
                subcores=sc.num_subcores, jax=jax.__version__,
                base_block=sc.num_lanes * sc.num_cores * sc.num_subcores)
    print("META", json.dumps(meta), flush=True)
    assert meta["base_block"] == B and info.generation == 7, meta
    os.makedirs(a.out, exist_ok=True)
    jl = open(os.path.join(a.out, "surface.jsonl"), "a")
    grid = GRID[:3] if a.quick else GRID
    if a.only:
        grid = select_cells(grid, a.only)
    arms = make_arms()
    key = jax.random.key(0)
    xs = {}
    for h, out, fracs in grid:
        if h not in xs:
            xs[h] = jax.random.normal(key, (8192, h), jnp.bfloat16)
        x = xs[h]
        idx = jax.random.randint(jax.random.key(out), (out,), 0, 8192, jnp.int32)
        s0 = jnp.array([0], jnp.int32)
        n_pr = rg.choose_num_row_subchunks(out, B, generation=7)
        n_main = old_rule(out)
        # compile + correctness + patch controls
        texts = {}
        t0 = time.time()
        for name, fn in arms.items():
            before = len(_CALLS)
            lowered = fn.lower(x, idx, s0, jnp.array([out], jnp.int32))
            if name.startswith("n"):
                assert _CALLS[before:] == [int(name[1:])], (name, _CALLS[before:])
            texts[name] = lowered.as_text()
            for end in (out, max(1, out // 8)):
                e = jnp.array([end], jnp.int32)
                y = fn(x, idx, s0, e)
                ref = x[idx[:end]]
                ok = bool(jnp.array_equal(y[:end], ref))
                assert ok, (h, out, name, end)
                assert y.shape == (out, h), (y.shape, out, h)
        assert texts["n1"].replace("arm_n1_", "A") != texts["n4"].replace(
            "arm_n4_", "A"), "expected-DIFFER control failed: patch inert"
        print(f"cell h={h} out={out} n_main={n_main} n_pr={n_pr} compiled+"
              f"bit-exact in {time.time() - t0:.1f}s", flush=True)
        for frac in fracs:
            end = max(1, int(round(out * frac)))
            args = (x, idx, s0, jnp.array([end], jnp.int32))
            for fn in arms.values():
                for _ in range(3):
                    fn(*args)
            jax.block_until_ready(fn(*args))
            for c in range(a.captures):
                per = with_retry(
                    lambda: _capture_in_tmp(arms, args, a.rounds, a.out))
                for name, r in per.items():
                    n = {"main": n_main, "pr": n_pr}.get(name) or int(name[1:])
                    rows = cdiv(end, B * n) * B * n
                    row = dict(hidden=h, out=out, frac=frac, end=end, arm=name,
                               n=n, capture=c, rows_gathered=rows,
                               padded=cdiv(out, B * n) * B * n,
                               module_us=statistics.median(r["module"]),
                               kernel_us=statistics.median(r["kernel"]),
                               cv_module=cv_core(r["module"]),
                               reps=len(r["module"]), basis="module",
                               other_ops={k: statistics.median(v) for k, v in
                                          r["other_ops"].items()},
                               executable_of=r["executable_of"],
                               **meta)
                    jl.write(json.dumps(row) + "\n")
                jl.flush()
            msg = " ".join(
                f"{nm}={statistics.median(per[nm]['module']):.1f}"
                for nm in arms)
            print(f"  frac={frac} end={end}: {msg}", flush=True)
    jl.close()
    open(os.path.join(a.out, "SURFACE_DONE"), "w").write("ok\n")


if __name__ == "__main__":
    main()
