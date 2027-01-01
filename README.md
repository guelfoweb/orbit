# Orbit

Orbit is a Python local-AI runtime with CPU execution by default. It combines local
chat, model-selected tools, file workflows and static artifact analysis. The
terminal and local web GUI share the runtime. Linux x86_64 is the qualified platform.

The runtime manages tools, sessions, evidence, verification and bounded repair.
The integrated llama.cpp backend handles tokenization, inference, streaming and
model state. Orbit builds its own vendored backend; no separate llama.cpp
installation or external inference server is required.

## Install and quick start

You need Python 3.11 or newer, Git, CMake and a C/C++ build toolchain. ANALYSIS
also requires bubblewrap. Memory and storage requirements depend on the model
and workload.

On Debian/Ubuntu with Python 3.11 or newer:

```bash
sudo apt install git build-essential cmake python3-venv bubblewrap
git clone https://github.com/guelfoweb/orbit.git
cd orbit
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
python3 scripts/build_native.py
```

Start the local server:

```bash
orbit server
```

Choose a model from the menu. If it is missing, Orbit offers to download it.
To store models on another disk, [set the model directory](#configuration-and-model-store)
first. Orbit selects the startup profile; normal use needs no tuning flags.
Loading and any startup warm-up depend on the model. Wait for `listening on`
before connecting.

Leave the server terminal running. In a second terminal, open the same checkout:

```bash
. .venv/bin/activate
orbit
```

The client connects to the local server. Exiting the client leaves the server
running; stop the server with Ctrl-C when finished. See `orbit --help` and
`orbit server --help` for options.

`/status` shows the client and server Orbit commits. If both are known and
different, startup and `/status` display a non-blocking build-mismatch warning.
The native server also publishes its identity in `/props` and its startup log.
Identity is captured from the installed source checkout once per process, so
updating a checkout does not relabel an already-running server. Packages without
Git metadata and older/external servers report an unknown commit. This is a
revision diagnostic, not an integrity check of local edits or compatibility
certification; it never restarts or disconnects a server.

## Web GUI

From an installed checkout, run `python3 -m gui.server` to connect to an existing
Orbit server on port 12120. Add `--manage-server --start-unloaded` to load a
model from the browser on [port 8770](http://127.0.0.1:8770/). The GUI defaults
to **All tools**, which matches `orbit --tools on`. See the
[GUI guide](gui/README.md) for startup and document follow-ups.

## Qwen4 Cyber expert memory

On Linux x86-64, open **LAB → Experts → Memory mode** with the [isolated CPU
backend](gui/experts/README.md) running. The CLI and web app control one native
server. A fresh installation uses **Orbit optimized** for the exact Qwen4
Cyber Q3_K_M artifact. **Adaptive** keeps a private ranking on this computer.
**Custom** keeps your manual selection separate. Existing v1 profiles stay
in Custom until you switch. The small preset ships with Orbit. You supply
the matching GGUF. This is an optional CPU feature, independent of the
production model registry and tool qualification.

## Supported models and qualification

The [model registry](src/orbit/native_llama/model_registry.json) contains these
verified native profiles. Verification applies to the exact model,
quantization, template and tested workflows, not every related variant.
This list is not a performance ranking.

| Model | Verified quantization |
|---|---|
| Gemma 4 26B-A4B | Q4_0 |
| Ornith 1.5 35B-A3B | Q4_K_M |
| Qwen 3.6 35B-A3B | Q4_K_M |
| Qwen3-Coder 30B-A3B Instruct | Q4_K_M |
| Qwen3.8 27B | Q4_K_M |
| Qwen3.8 Flash Next | UD-IQ1_M, three shards |
| Inkling 2 Mini (Mainline Support) | UD-Q4_K_M, UD-IQ2_XXS, UD-IQ1_S |

**Backend/CHAT qualification is separate from ANALYSIS semantic qualification.**
A working model integration and valid tool calls do not establish that its
explanations are correct.

Ornith has bounded ANALYSIS qualification on specific retained tests, but
retained reports also contain factual errors. It is not generally qualified
for accurate explanations across the semantic corpus.

Qwen3.8 Flash Next UD-IQ1_M retains backend/CHAT qualification on the tested
Dell configuration. It did not pass the retained ANALYSIS semantic cases.
That result does not extend to every Qwen model or quantization.

See the [qualification scope](docs/ANALYSIS_QUALIFICATION.md) and
[semantic baseline](docs/ANALYSIS_SEMANTIC_BASELINE.md) for evidence and limits.
No model in this table is presented as generally semantically qualified for
ANALYSIS.

## Inkling 2 Mini

Inkling uses a separate CPU/text backend family. Build it alongside the default
backend; the existing models keep their original backend:

```bash
python3 scripts/build_native.py --family mainline-support --jobs 4
orbit download unsloth/Inkling-2-Mini-GGUF --models-dir /srv/orbit-models
orbit server --model-id inkling2-mini-ud-q4-k-m --models-dir /srv/orbit-models --ctx 8192 --threads 6 --threads-batch 6 --batch 256 --ubatch 128 --think off --repack off
```

Change `--models-dir` to your configured model store. The registered download is
pinned to the Mainline_Support artifact, saved locally with a `.gguf` extension.
To install a lighter variant, pass its filename to `orbit download` and use
the corresponding `--model-id` in the server command.

```bash
orbit download unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ1_S.gguf --models-dir /srv/orbit-models
orbit download unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf --models-dir /srv/orbit-models
```

| Variant | Model ID | Bytes | SHA256 |
| --- | --- | ---: | --- |
| UD-Q4_K_M | `inkling2-mini-ud-q4-k-m` | 16,610,544,608 | `78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae` |
| UD-IQ1_S | `inkling2-mini-ud-iq1-s` | 7,764,293,056 | `17a7ff34acb0e1fe878309962458e0633172c7f93ffe3b1c4f5f6b317dc317db` |
| UD-IQ2_XXS | `inkling2-mini-ud-iq2-xxs` | 8,486,237,632 | `2f953a44281cf861b19ccfdb2ce65f7648e1e92bda4af3729893604fd907c544` |

Both lighter variants use the same compact PDF and DOCX workflow as Q4 in
the [GUI and CLI](gui/README.md#documents), including follow-up questions.

On the verified IQ1_S CPU profile with All tools and minimum reasoning effort,
Orbit lets Inkling reply directly or make a native tool call in one generation.
Calls go through Orbit's existing argument, permission and execution checks.
After a successful read-only observation, Inkling can use the evidence to
answer or select one more action through the same checks.
With the CPU layout above, consecutive AUTO turns can reuse an exact aligned
prefill checkpoint. Orbit keeps the shared 768-token prefix and a recent
matching prefix of up to 1,024 tokens. The first turn evaluates the full prompt.

Inkling accepts the named `reasoning_effort` values `none`, `minimal`, `low`,
`medium`, `high`, `xhigh` and `max` in native CHAT requests. `max` and `xhigh`
both map to 0.99 in this exact model's template. Explicit effort is passed to
the native template, including exact token counting; it does not insert custom
instructions into messages. The local GUI exposes all seven choices and starts
at **None**. None requests minimum effort, not a complete reasoning shutdown.
Higher effort does not guarantee more tokens or a slower response on every prompt.
Rebuild the mainline-support backend after updating to obtain this capability.
See [named effort controls](docs/MODEL_RESEARCH_QUALIFICATION.md#named-reasoning-effort).

Post-tool finals reserve 1024 internal reasoning tokens alongside their existing
bounded answer allowance. Native separated-reasoning CHAT uses incremental
visible output when streaming is requested; answers requiring evidence/citation
verification may still be delivered together after checking.

With the exact CPU configuration above, thinking off, None effort and no MTP, Inkling UD-Q4_K_M can
reuse one in-memory checkpoint of the first 1024 prompt tokens. The first long
request captures it; later requests must share those exact tokens and the same
model, template, native build, context and session identity. Short requests do
not use it. Reset, cancellation, completion errors or an ineligible configuration discard
it. Native calls carrying a tools payload are ineligible. A failed restore
clears native memory and falls back to ordinary prefill.
The observed checkpoint uses about 196 MiB plus a temporary copy; its hard limit
is 256 MiB. Set `ORBIT_ALIGNED_PREFIX_REUSE=0` before starting the server to
disable it. This reduces repeated prefill work; it does not accelerate token
generation or eliminate the first request's cold cost.
See [the checkpoint contract](docs/MODEL_RESEARCH_QUALIFICATION.md#inkling-aligned-prefill-checkpoint)
and [reasoning budgets](docs/MODEL_RESEARCH_QUALIFICATION.md#post-tool-finals-with-required-reasoning).

The Inkling profiles are text-only and run without MTP. Internal reasoning
remains active even with `--think off`. Orbit separates that reasoning from
visible answers and reserves the declared decision budget. The UD-Q4_K_M CPU
configuration passed five manually reviewed CHAT observations and the frozen
24-case tool-intent gate, with the executor intercepted. This qualifies tool
intent and protocol handling, not generated-code correctness or ANALYSIS
semantics. No general performance claim follows from these observations.

### Directional steering

Inkling 2 Mini UD-IQ1_S on CPU supports experimental directional steering in
the shared native server. It is off by default. Rebuild the mainline-support
family after updating. Close any resident model before extracting a direction
or starting a second local server.

Put matching prompts in two UTF-8 files with one prompt per non-empty line. Each
file accepts up to 256 prompts and 1 MiB. Each pair should ask for the same content while varying the target characteristic,
for example a one-sentence explanation versus a detailed explanation.

```bash
orbit build-direction --models-dir /srv/orbit-models \
  --target-prompts concise.txt --contrast-prompts detailed.txt --out style.direction
orbit server --model-id inkling2-mini-ud-iq1-s --models-dir /srv/orbit-models \
  --repack off --dir-steering-file style.direction --dir-steering-scale -0.5
```

Orbit collects the last prompt token's activation at each of IQ1_S's 48
executed layer slots, including separate slots for repeated passes. It
normalizes the summed paired differences and saves a model-bound bank of
48 × 2,304 floats. Extraction defaults to feed-forward outputs. Pass
`--component attn_out` to build a separate direction for attention outputs.
The running server uses the component stored in its direction file.

At each selected output, Orbit computes `y - scale * d * dot(d, y)`. A
negative scale amplifies the target direction and a positive scale suppresses
it. A scale of zero uses ordinary inference. Start with a small magnitude
and compare on prompts outside the extraction set. Length, accuracy and
tool choice can change with the direction and scale.
[DS4 directional steering](https://github.com/antirez/ds4/blob/main/dir-steering/README.md)

The direction and scale are fixed for the life of the loaded context. To
change either, start a new server. The backend verifies the exact GGUF,
validates the bank and exposes the active component, scale and fingerprint
in `/props`. The terminal and [GUI](gui/README.md#directional-steering) can
connect to that same runtime.

## Chat and tools

Ask a question or request a task, for example:
`Use system_info to describe this computer.` Tools are on by default and can
run local shell commands; the model chooses when to use them. Use `/tools off`
for chat without tools and `/tools on` to restore access.

| Client command | Purpose |
|---|---|
| `/help` | List commands and their syntax. |
| `/status` | Inspect the active model and runtime settings. |
| `/read <source> [prompt]` | Read a local document or URL. |
| `/reset` | Clear the conversation and saved session. |
| `/exit` | Close the client. |

Use `/read "reports/Quarterly review.docx"` to preview Word main-body text.
Add a question after the path to ask Orbit about the extracted text. The same
command accepts PDFs with selectable text. Quote paths containing spaces.
With tools on, workspace reads using `cat`, `head` and `tail` use the same
document extractors. Large documents return bounded excerpts. Word reads
support files up to 32 MiB and report the source SHA-256.

## ANALYSIS and its limits

Use `/analysis path/to/artifact` to investigate one local artifact, and `/chat`
to return to chat. ANALYSIS combines deterministic extraction and decoding with
model-guided investigation. Generated Python actions run in a resource-bounded
bubblewrap sandbox with a read-only input and network access denied.

The canonical Markdown report puts attested indicators and decoded values
before unverified model answers. It retains provenance, evidence coverage,
open questions and the reason the investigation stopped. A complete report
records the work performed; it does not mean the investigation answered every
question or established all of the artifact's behavior.

Source acquisition, delivery to the model and proof of a conclusion are distinct.
Review model interpretations against the evidence, especially claims about
remote content or behavior not observed. The
[semantic baseline](docs/ANALYSIS_SEMANTIC_BASELINE.md) records required facts,
known errors and unknowns; automatic integrity checks do not replace semantic
review.

## Configuration and model store

Downloads and the server use the same model directory: `models/` in a checkout,
or `~/.cache/orbit/models` outside one. To choose a writable location:

```bash
orbit config models-dir /mnt/data/orbit-models
orbit config models-dir
```

The first command creates the directory if needed and saves the setting; the
second shows the effective directory. Existing models are not moved. When
copying models, retain the `<owner>--<repo>/` subdirectories.

Precedence is an explicit command's `--models-dir`, then `ORBIT_MODELS_DIR`,
then the saved setting, then the default.

You can also download before starting the server, for example:

```bash
orbit download ornith-ai/Ornith-1.5-35B-A3B-GGUF/Ornith-1.5-35B-Q4_K_M.gguf
```

For a multi-shard GGUF, request its first shard. Orbit downloads the complete
set, reports per-shard progress, resumes interrupted transfers and reuses
complete shards. Keep the shards together; they appear as one model in the
menu. Rerun the same command to finish an interrupted set. Exact repository and
GGUF names are in the registry; options are in `orbit download --help`.

Single files and shards retain a `.part` beside the destination across
interruptions. Rerun the same command to resume; progress includes the bytes
already downloaded. Transfers use a 30-second socket inactivity timeout and
at most four attempts with bounded backoff. Only a complete transfer matching
the declared size is published by atomic rename. Existing final files are reused.
See [download recovery](docs/DOWNLOAD_RECOVERY.md) for server compatibility and
integrity limits.

## Development and tests

For the lightweight, artifact-free [core CI gate](docs/CORE_CI.md), run:

```bash
python3 scripts/check_core.py
```

The project uses `unittest`. From the checkout, run the non-live suite:

```bash
TMPDIR=/tmp PYTHONPATH=src python3 -m unittest discover -s tests -q
```

Some qualification tests require external, hash-pinned corpus files. Follow
[AGENTS.md](AGENTS.md) for provisioning and contribution gates. ANALYSIS changes
must preserve the [deterministic cross-sample gate](tests/test_analysis_cross_sample_gate.py);
claims of semantic improvement also require comparison against the
[semantic baseline](docs/ANALYSIS_SEMANTIC_BASELINE.md), with no regressions on
applicable criteria.

The [tool-intent qualification gate](docs/TOOL_INTENT_QUALIFICATION.md) checks
24 frozen bilingual intents with tool execution intercepted. Its retained-response
replay runs offline and emits JSON and Markdown capability results.

## Optional Intel GPU execution

CPU remains the default. Inkling's mainline text backend also has an optional,
experimental Intel integrated GPU variant using Vulkan. It is built separately;
selecting GPU never substitutes a CPU backend silently. Other model families
continue to use CPU. MTP and multimodal input are unavailable in this variant.

Build dependencies include Vulkan development files, SPIR-V headers, and a
`glslc` compiler supporting `GL_EXT_integer_dot_product`. Older distribution
compilers may not support that feature; select a newer one explicitly:

```bash
python3 scripts/build_native.py --family mainline-vulkan --glslc /path/to/glslc
orbit server --model-id inkling2-mini-ud-q4-k-m --accelerator intel-gpu
```

Use `--accelerator cpu` or omit the flag for CPU. The server reports the actual
device and assigned GPU layers in `/props` under `acceleration`. Startup fails
if no integrated Intel Vulkan device or no GPU-assigned layers are available.
GPU host defaults are one inference thread and one batch thread; the process
prefers two available efficient cores on hybrid CPUs. This profile does not
borrow CPU calibration or the CPU-only aligned-prefix checkpoint policy.

The local GUI offers **CPU (default)** and **Intel GPU (experimental)** beside
each available model. Changing the device restarts the GUI-owned server and
starts a new chat, preserving the old saved conversation. A failed startup
attempt restores the previous owned selection when possible. Externally
started servers remain under their operator's control. Selecting the already
loaded model on the same device offers **New chat** and keeps its weights and
compiled kernels resident; a changed model/device still requires loading.

A separate GPU prefill checkpoint is available only by explicit opt-in with
`ORBIT_GPU_ALIGNED_PREFIX_REUSE=1`; it is off by default. The common
`ORBIT_ALIGNED_PREFIX_REUSE=0` switch also disables GPU reuse. Exact layout is
ctx8192, threads1/1, batch256, ubatch128, None effort, thinking off, full offload
and MTP off. It can reuse an exact 1024-token prefix in the same bound context,
using one checkpoint capped at 256 MiB. First/short requests remain cold.
With the registered Inkling UD-IQ1_S, Intel GPU also supports native AUTO tool
calling at None effort. The same opt-in enables its separate 768-token AUTO
checkpoint on Vulkan. The retained 1024-token GPU observation covers the
private IQ3 runtime. See the [GPU checkpoint contract](docs/MODEL_RESEARCH_QUALIFICATION.md#experimental-intel-gpu-checkpoint).

The Vulkan source is a hash-bound overlay on the mainline source, with its own
build directory, libraries, source and patchset identities. CPU sources and
libraries are preserved. GPU speed depends on the device and workload; model
identity recognition does not extend CPU tool/ANALYSIS qualification to GPU.
