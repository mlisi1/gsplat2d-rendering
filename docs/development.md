# Development

## Build from source

```bash
CUDA_HOME=/usr/local/cuda-12.8 TORCH_CUDA_ARCH_LIST="8.6;12.0" MAX_JOBS=4 \
    python setup.py build_ext --inplace
```

`MAX_JOBS` limits parallel compiler jobs; the CUDA files need a lot of
memory each.

## Tests

```bash
PYTHONPATH=src:tests python -m pytest tests
```

`tests/reference_render.py` implements the rasterizer's math in float64,
every pixel against every splat. It is the specification: a behaviour
change goes into it first, then into the kernel. The suite checks the
kernel against it in every mode, both primitives, edge cases (near
plane, image borders, degenerate splats, equal depths), and every
renderer path (culling, filters, display modes, supersampling,
streaming) bit for bit against brute force.

`tests/cpp/` builds against an installed C++ package and renders one
disc; its exit code is the result.

### Before pushing

There is no CI: hosted runners have no GPU. `tools/run-tests` runs the
suite, plus the C++ smoke test when the C++ package differs from
`origin/main` (or with `--cpp`; `CUDACXX` or `CUDA_HOME` picks the
compiler, `CMAKE_CUDA_ARCHITECTURES` the GPU, default `native`). It
refuses a built extension older than its CUDA sources, since the tests
would pass against stale kernel code. On a clean tree it records the
tested commit, and the pre-push hook refuses commits it hasn't passed.
Enable the hook once per clone:

```bash
git config core.hooksPath tools/hooks
tools/run-tests && git push
```

The tests run before the push, not inside the hook: git opens the
connection first, and GitHub drops it during a minutes-long hook.
Pushes that only touch the docs site need no test run. Skip the check
once with `git push --no-verify`.

## Benchmarks

`tools/bench.py` runs configurations of the renderer on your own model
and reports time per frame, per-stage times, splats and splat-tile
pairs, and PSNR and bit-exactness against the first configuration:

```bash
python tools/bench.py scene.ply --orbit 8 --configs brute,culled,fp16_culled,ss2
python tools/bench.py scene.ply --cameras eval_cameras.json --kernels
```

| Flag | |
|---|---|
| `--configs` | comma-separated names from `tools/bench_setup.py` (`brute`, `culled`, `fast_sort`, `fp16`, `sh1`, `max_sigma2`, `leaf1k`, `ss2`, ...) |
| `--orbit N`, `--size`, `--fov`, `--up`, `--orbit-radius` | orbit cameras around the model |
| `--cameras FILE`, `--every N` | cameras from a JSON file instead |
| `--lowpass` | force the surfel low-pass on or off |
| `--reps` | frames timed per view |
| `--kernels` | per-kernel GPU times |
| `--save FILE`, `--compare FILE` | check one configuration's images across commits |

Report an optimization on and off, against brute force, on more than one
model.

## Clean-room rule

The rasterizer is written from papers and documentation only (see
[provenance](rasterizer.md#provenance)), so the library can stay
Apache-2.0. Don't open, copy or translate code from
`diff-surfel-rasterization`, `diff-gaussian-rasterization`, Inria
`gaussian-splatting`, or any GPL implementation when working on it.
Comparing outputs against other renderers is fine.

## Docs

This site is MkDocs Material, built from `docs/` and deployed to GitHub
Pages by `.github/workflows/docs.yml` on every push to `main`. Preview
locally:

```bash
pip install "mkdocs<2" mkdocs-material
mkdocs serve
```
