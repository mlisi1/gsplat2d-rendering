# Profiling and logging

## Stage timings

Off by default: timing each stage forces a `torch.cuda.synchronize()`,
overhead the render loop shouldn't pay just to have profiling available.

```python
renderer.enable_profiling()
renderer.render(camera)
renderer.get_last_timings()      # {"cull": 0.03, "rasterize": 4.8, "copy_to_cpu": 0.7, ...} in ms
renderer.get_profiling_stats()   # per stage: count, mean_ms, min_ms, max_ms, total_ms
renderer.reset_profiling()       # clear the statistics, keep profiling on
renderer.disable_profiling()
```

`Renderer` and its `SplatRenderer` share one profiler, so both report
one breakdown. Stages include `cull`, `gather`, `rasterize`,
`supersample` and `copy_to_cpu`, depending on the options in use.

## Logging

Messages go through `print`, tagged by module
(`[gsplat2d_rendering:io.ply] Loaded ...`), not through Python's
`logging`, so there is no logger to configure:

```python
gs2d.set_verbosity(gs2d.SILENT)    # 0: errors only (to stderr)
gs2d.set_verbosity(gs2d.NORMAL)    # 1: default, warnings and info
gs2d.set_verbosity(gs2d.VERBOSE)   # 2: diagnostics: octree statistics, leaf histograms
```
