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
