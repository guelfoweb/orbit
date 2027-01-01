# Expert memory for Qwen4 Cyber

Use the same CPU backend from the terminal and the [Experts tab](http://127.0.0.1:8770/lab?tab=experts).
This is an optional, hash-pinned Linux x86-64 backend. The main model registry
and other native families stay unchanged.

## Install from a clean Git checkout

Use Python 3.11 or newer in a virtual environment with Git, CMake, a C11 compiler
and a C++ compiler. Run from the repository root.

```sh
python3 -m pip install -e .
python3 gui/experts/install.py --build --jobs 2
python3 gui/experts/serve.py /path/to/Qwen4-35B-A3B-Cyber-Q3_K_M.gguf
```

The installer stages the tracked sources in `gui/.runtime/experts-cpu`, applies
the isolated CPU patch there and builds llama.cpp and the observer. No other
checkout or downloaded binaries are required. Stop the backend before updating
it. For a different source revision, build in a new directory by passing a
directory to the installer and the same path with `--root` to the launcher.
A wheel supplies the CLI and the preset. The GUI and native build use the Git
checkout. The optional native backend is separate from the standard installation.

Keep the server running. In another terminal with the same virtual environment
start the web interface.

```sh
python3 -m gui.server --base-url http://127.0.0.1:12120 --port 8770 --workdir .
```

Open **LAB → Experts**. The server owns the model, so switching models from the
GUI requires a GUI-managed server. For this setup use the launcher above. A
running Orbit server or GUI on either port must be stopped first or assigned a
different port. Only one instance should manage a given user's profile at a time.

## Choose a mode

Select **Memory mode** and press **Apply mode**. The active mode appears in
**Expert memory**. The choice applies to the loaded model and persists across
restarts. The corresponding terminal commands are alternatives.

| GUI | CLI | What persists |
|---|---|---|
| Orbit optimized | `orbit experts mode optimized` | Starts each load from the same shipped selection and ranking. Runtime cache pages can change during use. |
| Adaptive | `orbit experts mode adaptive` | Starts from the preset and remembers a local ranking after completed model calls. The pinned set stays fixed. |
| Custom | `orbit experts mode custom` | Restores your own pinned pairs and budgets. Starts empty if you have never saved a manual selection. |

Check the active server with `orbit experts status` or `orbit experts status --json`.
Use `--port` for another local port. An older manually saved profile opens in
Custom. Switching modes preserves both your manual settings and the learned
ranking. Disabling tracking only stops the heatmap. Adaptive keeps updating
the ranking on completed calls. An interrupted call leaves the last saved
ranking intact.

In Custom, open **Expert memory → Manage**. Select cells on the heatmap or use
**Select most used** after a trace. Choose pinned and dynamic budgets and press
**Save & apply**. Warm start is optional for manual selections. To trace a
single tools-off prompt, use **Run & trace** or run the commands below.

```sh
orbit experts mode custom
orbit experts run "Name the four seasons." --max-tokens 64
orbit experts save --most-used --budget-mib 64 --cache-gib 2 --warm-start on
orbit experts status
```

Use `orbit experts on`, `orbit experts watch` and `orbit experts off` to trace
normal client traffic. `orbit experts clear` in Custom removes the manual
selection. It leaves the packaged profile and the separate Adaptive ranking
intact. Select Orbit optimized at any time to return to the shipped baseline.

## Scope and memory requirements

The preset is bound to the exact 28,613,062,496-byte Qwen4 Cyber Q3_K_M GGUF
with SHA-256 `93999a8a5ab2e1ba5fc159319ad97042a40f77a8e9c488d2e6412cb41df772c0`.
It contains 393 layer/expert pairs, a 512 MiB pinned budget, 6,297 ranked
pairs from local use, and an 8 GiB dynamic ceiling. It contains no prompts,
answers, model weights, offsets or KV state. The ranking is a starting point.
Hit rate and speed depend on the workload. All experts remain available to
the model router.

Linux needs a sufficient locked-memory allowance for the pinned pages.
Check `ulimit -l` if pinning fails. In Custom you can select a smaller set.
Leave additional RAM for shared tensors, context, the desktop and temporary
reads. Linux can reclaim dynamic pages. Under pressure the loader can skip
preloading. Inspect `residency.warm_start` for the actual restored count.
Prompt caching is separate from expert residency.

Settings are stored privately under `~/.orbit/expert-profiles/`, keyed by
the model digest. The original `.json` stores Custom, `.mode.json` stores
the choice and `.adaptive.json` stores numeric hit scores. The preset is
verified before use. Local scores cannot supply file offsets or override a
preset's budgets. Warm start is independent of permission to use tools.
