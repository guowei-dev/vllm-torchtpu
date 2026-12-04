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
    with jax.profiler.trace(trace_dir):
        out = None
        for k in range(k_rounds):
            order = names[k % len(names):] + names[:k % len(names)]
            if k % 2:
                order = order[::-1]
            for a in order:
                out = arms[a](*args)
        jax.block_until_ready(out)
    data = jax.profiler.ProfileData.from_file(_pick_plane_file(trace_dir))
    plane = data.find_plane_with_name("/device:TPU:0")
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
    mods.sort()
    starts = [m[0] for m in mods]
    import bisect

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
    return per


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.environ.get("RESULT_DIR", "/tmp"))
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--captures", type=int, default=2)
    p.add_argument("--quick", action="store_true")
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
                with tempfile.TemporaryDirectory(dir=a.out) as td:
                    per = capture(arms, args, a.rounds, td)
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
