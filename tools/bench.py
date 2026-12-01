# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Benchmark and ablate the renderer on a real model.

Each config (tools/bench_setup.py: CONFIGS) renders every camera through
`Renderer`, the path most callers use, and reports wall time per frame,
the profiler's per-stage split, splats and splat-tile pairs, and the image
against the first config (min PSNR over views, and whether every view is
bit-identical). Configs that share load options share one loaded model;
models are loaded one at a time.

    python tools/bench.py MODEL.ply --cameras eval_cameras.json
    python tools/bench.py MODEL.ply --orbit 5 --size 1280x720 --configs brute,culled,fp16
    python tools/bench.py MODEL.ply --orbit 5 --save base.pt     # then, after a change:
    python tools/bench.py MODEL.ply --orbit 5 --compare base.pt  # first config vs saved

`--kernels` adds a per-CUDA-kernel breakdown (torch.profiler). Octree
configs build or load the octree cache next to the PLY, and reorder the
model for every config loaded with it; splats at equal depth keep model
order, so compare saved images only between runs with the same --configs.
"""
from __future__ import annotations

import argparse
import gc
import re
import sys
import warnings
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gsplat2d_rendering as gs2d  # noqa: E402
from bench_setup import CONFIGS, DEFAULT_CONFIGS, eval_cameras, orbit_cameras, psnr  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ply")
    p.add_argument("--cameras", help="eval_cameras-style JSON (see bench_setup.eval_cameras)")
    p.add_argument("--every", type=int, default=4, help="use every Nth view of --cameras")
    p.add_argument("--orbit", type=int, default=5, help="orbit views when --cameras is not given")
    p.add_argument("--size", default="1280x720")
    p.add_argument("--fov", type=float, default=60.0)
    p.add_argument("--up", choices="xyz", default="z")
    p.add_argument("--orbit-radius", type=float, default=50.0,
                   help="orbit radius as a percentile of splat distances from the median; "
                        "small values put the cameras inside the scene")
    p.add_argument("--lowpass", choices=["header", "on", "off"], default="header",
                   help="surfel low-pass: from the PLY header (default on), or forced")
    p.add_argument("--configs", default=DEFAULT_CONFIGS,
                   help=f"comma-separated, first is the image reference; known: {','.join(CONFIGS)}")
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--kernels", action="store_true")
    p.add_argument("--save", help="save the first config's images here")
    p.add_argument("--compare", help="compare the first config's images against this file")
    return p.parse_args()


def load(args, load_kw):
    lowpass = {"header": None, "on": True, "off": False}[args.lowpass]
    return gs2d.load_gaussian_model(args.ply, device="cuda", surfel_lowpass=lowpass, **load_kw)


def attach_octree(args, model, spec: dict):
    """`spec`: {"leaf_max": N, "lod": bool}. Without LOD the octree comes
    from the on-disk cache (one file per leaf size); with LOD it is built
    in memory, to keep proxies out of a cache other tools share."""
    xyz = model.xyz.float().cpu().numpy()
    leaf_max, lod = spec.get("leaf_max", 5000), spec.get("lod", False)
    if not lod:
        octree = gs2d.load_or_build_octree(args.ply, xyz, leaf_max=leaf_max, build_index=True)
    else:
        octree = gs2d.build_octree(xyz, leaf_max=leaf_max)
        if lod:
            from gsplat2d_rendering.lod import build_leaf_proxies
            np_ = lambda t: t.float().cpu().numpy()
            (octree.proxy_xyz, octree.proxy_scale, octree.proxy_rotation, octree.proxy_opacity,
             octree.proxy_features_dc) = build_leaf_proxies(
                octree, xyz, np_(model.get_opacity), np_(model.get_scaling),
                np_(model.get_rotation), np_(model.features_dc))
    model.reorder_(torch.from_numpy(octree.flat_indices).to("cuda"))
    return octree


def octree_spec(name: str):
    spec = CONFIGS[name][1].get("octree")
    return None if not spec else ({} if spec is True else dict(spec))


def kernel_breakdown(renderer, cams) -> list[tuple[str, float]]:
    from torch.profiler import ProfilerActivity, profile
    warnings.filterwarnings("ignore", message="Profiler clears events")
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for c in cams:
            renderer.render(c)
        torch.cuda.synchronize()
    totals = defaultdict(float)
    for e in prof.key_averages():
        us = getattr(e, "device_time_total", None) or getattr(e, "cuda_time_total", 0.0)
        if us > 0:
            name = re.sub(r"\(anonymous namespace\)::|void ", "", e.key)
            name = re.split(r"[<(]", name)[0].split("::")[-1] or e.key[:40]
            totals[name] += us / 1e3 / len(cams)
    return sorted(totals.items(), key=lambda kv: -kv[1])


def run_config(name, renderer, cams, reps, ref, kernels):
    for c in cams:  # warm-up: allocator, lazy init
        renderer.render(c)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        for c in cams:
            renderer.render(c)
    ms = (time.perf_counter() - t0) / reps / len(cams) * 1e3

    renderer.enable_profiling()
    for c in cams:
        renderer.render(c)
    stages = {k: v["mean_ms"] for k, v in renderer.get_profiling_stats().items()}
    renderer.disable_profiling()

    images, splats, pairs = [], 0, 0
    with torch.no_grad():
        for c in cams:
            out = renderer._rasterizer.render(c)
            images.append(torch.cat([out.rgb, out.depth[None]]).cpu())
            splats += out.num_rendered
            pairs += out.num_pairs
    row = dict(name=name, ms=ms, stages=stages, splats=splats / len(cams), pairs=pairs / len(cams))
    if ref is not None:
        row["psnr"] = min(psnr(a[:3], b[:3]) for a, b in zip(images, ref))
        row["exact"] = all(torch.equal(a, b) for a, b in zip(images, ref))
    if kernels:
        row["kernels"] = kernel_breakdown(renderer, cams)
    return row, images


def report(rows):
    print(f"\n{'config':16s} {'ms/frame':>9s} {'splats':>11s} {'pairs':>11s} {'PSNR':>8s}  exact")
    for r in rows:
        p = "ref" if "psnr" not in r else ("inf" if r["psnr"] == float("inf") else f"{r['psnr']:.1f}")
        e = "" if "exact" not in r else ("yes" if r["exact"] else "no")
        print(f"{r['name']:16s} {r['ms']:9.2f} {r['splats']:11,.0f} {r['pairs']:11,.0f} {p:>8s}  {e}")
    names = [n for n in rows[0]["stages"] if any(r["stages"].get(n, 0) >= 0.05 for r in rows)]
    print("\nstages (ms; profiling syncs after each stage, so they add up to more than ms/frame):")
    print(f"{'config':16s} " + " ".join(f"{n[:10]:>10s}" for n in names))
    for r in rows:
        print(f"{r['name']:16s} " + " ".join(f"{r['stages'].get(n, 0):10.2f}" for n in names))
    for r in rows:
        if "kernels" in r:
            print(f"\nkernels, {r['name']} (ms/frame, GPU):")
            for k, v in r["kernels"][:12]:
                print(f"  {v:8.2f}  {k}")


def main():
    args = parse_args()
    gs2d.set_verbosity(0)
    names = args.configs.split(",")
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        sys.exit(f"unknown configs: {unknown}; known: {list(CONFIGS)}")
    # One model load per (load options, octree spec). Configs without an
    # octree join the first octree spec seen with their load options, so
    # they share its row order and compare bit for bit.
    load_key = lambda n: repr(sorted(CONFIGS[n][0].items()))
    first_spec: dict[str, dict] = {}
    for n in names:
        if octree_spec(n) is not None:
            first_spec.setdefault(load_key(n), octree_spec(n))
    groups: dict[str, list[str]] = {}
    specs: dict[str, dict | None] = {}
    for n in names:
        spec = octree_spec(n) if octree_spec(n) is not None else first_spec.get(load_key(n))
        key = f"{load_key(n)}|{None if spec is None else sorted(spec.items())}"
        groups.setdefault(key, []).append(n)
        specs[key] = spec

    w, h = (int(v) for v in args.size.split("x"))
    cams, ref, rows, results = None, None, [], {}
    for key, members in groups.items():
        model = load(args, CONFIGS[members[0]][0])
        if cams is None:
            cams = (eval_cameras(args.cameras, args.every) if args.cameras else
                    orbit_cameras(model.xyz, args.orbit, w, h, args.fov, args.up, args.orbit_radius))
        octree = attach_octree(args, model, specs[key]) if specs[key] is not None else None
        for n in members:
            kw = dict(CONFIGS[n][1])
            use_octree = kw.pop("octree", False)
            renderer = gs2d.Renderer(model, octree=octree if use_octree else None,
                                     culling_enabled=use_octree, **kw)
            print(f"[{n}] {model.num_points:,} splats, SH {model.active_sh_degree}, "
                  f"low-pass {model.surfel_lowpass}, {len(cams)} views", flush=True)
            results[n] = run_config(n, renderer, cams, args.reps, None if n == names[0] else ref,
                                    args.kernels)
            if n == names[0]:
                ref = results[n][1]
            del renderer
        del model, octree
        gc.collect()
        torch.cuda.empty_cache()
    rows = [results[n][0] for n in names]
    report(rows)
    if args.save:
        torch.save(ref, args.save)
    if args.compare:
        base = torch.load(args.compare)
        exact = all(torch.equal(a, b) for a, b in zip(ref, base))
        worst = min(psnr(a[:3], b[:3]) for a, b in zip(ref, base))
        print(f"\n{names[0]} vs {args.compare}: min PSNR {worst:.1f} dB, bit-identical: {exact}")


if __name__ == "__main__":
    main()
