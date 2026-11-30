# Orbit GUI

The browser and terminal use the same Orbit checkout, native server, tool
executor and evidence store. The browser interface is in English. The model
answers in the user's language.

## Start

Install Orbit in the current checkout following the [project README](../README.md#install-and-quick-start).
For any registered Inkling 2 Mini variant, build its shared native family.
Choose a [model download](../README.md#inkling-2-mini) if the model is missing:

```bash
python3 scripts/build_native.py --family mainline-support --jobs 2
```

From the checkout with its virtual environment activated:

```bash
python3 -m gui.server --manage-server --start-unloaded --workdir .
```

Open [Orbit](http://127.0.0.1:8770/), then choose a model under **Models**.
The GUI starts the same native server that the terminal uses. With that server
running, start `orbit --tools on --workdir .` in a second terminal. Both
clients use `http://127.0.0.1:12120` by default. You can also start
`orbit server` yourself and connect the GUI without `--manage-server`.
An externally started server keeps ownership of its model.

## Directional steering

In a GUI-managed server, open **Models** and select **Configure** beside the
model. Choose the device below the model name. For CPU, the form allows thread
counts and CPU weight repacking. The form displays the configured defaults.
On IQ1_S, use **Choose file** to import a direction into the workspace or
enter an absolute or workspace-relative path. Set the steering scale before
applying the configuration.
Select **Apply settings** or **Load model** to start the server with those
options. The browser remembers the configuration after a successful load.
Intel GPU uses its tuned startup profile.

For a server started from the terminal, start the
[native server with a direction file](../README.md#directional-steering).
Connect the GUI to that running server with

```bash
python3 -m gui.server --base-url http://127.0.0.1:12120 --workdir .
```

Open [Orbit](http://127.0.0.1:8770/). The model badge shows the live scale
and its tooltip shows the activation component.

### LAB

Open **LAB** in the managed GUI or visit [the full LAB page](http://127.0.0.1:8770/lab).
Select a verified local model for baseline runs. To compare steering scales,
load Inkling IQ1_S on CPU, choose an
**Experiment** and **Prompt variant**, and describe the desired answer in
**Expected result**. For example, with **Red kite**, enter “The character names
the red kite as the only object in the box.”

**Evaluate scales** runs the same guided prompt at scale zero and at two preset
scales. Inkling judges the three answers against the expected result with
steering and tools off. When the baseline misses the goal, LAB suggests the
smallest tested change that meets it. Read the answers to check the verdict.
Expand **Other tested scale** for the third response. **Live run** follows
extraction, prefill, token generation, judgment and restoration. **Direction
map** becomes available after extraction. Select a stage to see its physical
layer, pass through the loop and strongest hidden coefficients. Preview a
scale between −2 and 2, or follow the scale the run is using. The map shows
the change per unit of projection. During the two guided steering trials,
each stage also displays the measured projection before and after the edit.
Select a stage to see its activation RMS and eight actual hidden values on
both sides of the edit, for the sampled token identified above the map.
**Activation history** plots Before and After for the same stage throughout
the comparison. Choose a trial and a measurement, then click the chart or
use **Inspect sample** to read the values at a specific token. Orbit keeps the
current comparison in memory, one sample per eight generated tokens.
Rebuild the mainline CPU bridge with
`python3 scripts/build_native.py --family mainline-support` to enable this
measurement on checkouts with an older native library.
**Save direction** writes the proposed bank to your workspace on request, and
**Open in Models** fills in the path and the suggested scale. Evaluation
restores the original startup settings and keeps the conversation.

For a manual comparison, choose a guided sample in LAB.
Run it with steering off to record a baseline. Apply a compatible direction
in **Models**, reopen **LAB**, and run the same sample with steering active.
The two results show the answer, live scale, token counts, elapsed time, and
finish reason. Each request uses the sample alone, tools off, temperature zero,
and minimum reasoning effort. The run results are kept in the current browser
tab. The finish reason describes generation completion, including a token
limit, while the answer text shows what the model chose to say.

Edit **Test prompt** or choose **Custom prompt** to type a baseline of your
own. **Run baseline** temporarily turns off active steering and restores the
previous settings after the response. In this mode, **Expected result** is an
optional note displayed with the answer in the browser tab. In a guided run,
Inkling uses it to assess the answers and suggest a scale. Guided samples use
paired examples built into LAB.

In **Custom prompt**, choose **Use paper-plane example** or paste the same
Italian example into **Test prompt**. Enter `Il custode nomina l’aeroplanino.`
in **Expected result** and select **Evaluate scales**. The LAB uses the
puppet-show direction and assesses the three answers against the typed result.

**Build and save preset direction**, under **Manual direction tools**, uses the
paired examples for the selected sample. Orbit
stops its model, runs the shared CPU extractor, reconnects the original model,
and saves an `.ff.direction` file under the workspace's attachments directory.
**Open in Models** fills in its path and starting scale. The sample itself is
held out from extraction.

**Direction map** shows the eight largest coefficients by absolute
value for each execution stage, retaining the sign and zero-based hidden
index. A repeated layer pass has its own stage. The panel describes the
generated bank. The per-input activation change also depends on the model's
live activation and the selected scale.

## Choose tools

Use **Tools → Custom…** to select individual tools, then choose **Use selected
tools**. Reopen the list with **Configure tools**. **Off** hides attachment and
web search actions. The custom selection stays available when you switch modes
or refresh the browser.

Choose **Web search** for searches by query or **Read workspace files** to attach
and read local text, PDF and DOCX files. These are independent in Custom and
work with **Terminal commands** disabled. **Read web pages from a URL** grants
page fetching separately from search. **Terminal commands** can still run shell
commands with file and network access when enabled.

From the terminal, use `orbit --tools web_search,read_file` for the equivalent
selection or add `fetch_url` to allow opening web pages.

## Documents

**All tools** is the default. Attach a PDF or DOCX up to 32 MiB, or name an
existing file relative to the workspace. Click an attachment name in the
transcript to copy its path. In the terminal you can also use
`/read "path to document.docx"` for a preview.

Inkling UD-Q4_K_M, UD-IQ1_S and UD-IQ2_XXS can use a compact read at minimum
reasoning effort. The model chooses the action, then Orbit validates the path
and executes the read through the regular tool executor. In the same conversation you can ask
about the document again without attaching it again. Orbit retains a bounded
view of the dialogue and verifies a fresh read. Requests requiring other
actions or a larger history use the standard tool workflow. The compact
document stages use a separate smaller internal reasoning budget.

## Local controls

**Stop** cancels the current turn. **Disconnect** releases a GUI-owned model's
memory. Saved conversations are accessible from **Conversations**.

The GUI listens on loopback. It checks the HTTP host and requires the Orbit GUI
header on API requests. With tools enabled, the selected model can request
operations through the same workspace tools as the CLI.

An existing sealed operator-owned snapshot can still be selected by its local
deployment. A fresh checkout uses the checked-out runtime directly.
