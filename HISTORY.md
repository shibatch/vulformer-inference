# Release history

## 0.2.0

### Switch models without restarting the server

You can now keep the browser open and switch between local models in the
**Models** tab. The server runs one model at a time. Your existing
`--model` command still works. You can add `--model-dir` to start with
that model and choose another one later.

To choose a model after startup, point the server at a directory. For
example, if your models are under `$HOME/llm_models`, run this from the
directory where you followed the [Quick Start](README.md#quick-start).

```sh
./install/bin/vulformer-server --model-dir "$HOME/llm_models" \
  --host 127.0.0.1 --port 8080 \
  --log-dir "$HOME/vulformer-logs" --loglevel 2 --check all --trace all \
  --startup-cache-dir "$HOME/.cache/vulformer"
```

Open <http://127.0.0.1:8080/> and select **Models**. You can click a
filename as soon as it appears, even while the server is still listing
other folders. Vulformer checks support when you select a model and
shows a message if the file is unsupported. Selecting a name leaves
the current model running. Choose **Load** or **Switch model** when
you are ready. The first load can take longer while Vulformer verifies
the selected files. Use **Rescan** after adding or replacing files.

The example keeps access on your computer. Anyone who can reach the
server can switch or unload models.

### What happens to my chats when I switch?

When you switch models, Vulformer lets requests already in progress
finish before it unloads the current model. You can also choose
**Unload** to free its memory and keep the server running.

Your browser keeps your saved chats. Switch back to the original model
to continue one. The first reply may take longer because Vulformer
reads the conversation again to rebuild its cache.

Applications using the Responses API should start a new response chain
after a reload. A previous response ID belongs to the old model instance.
See [model management over HTTP](doc/API.md#local-model-management) and
the [C SDK](doc/API.md#c-sdk) to switch models from an application.

### Processing long prompts on Vulkan GPUs

Vulformer can process more prompt tokens together for several quantized
GGUF formats, including Q5_K and Q4_0. This reduces repeated reads of
model weights and can shorten the wait for the first token. The benefit
depends on the model, GPU and available memory. You do not need to
change your launch options.

### A fix for queued requests

With `--gpu-admission queue`, the server could stop unexpectedly when
it had to rearrange the cache to make room for a waiting request.
Vulformer now keeps the GPU memory reserved for that request while it
moves other data. As the conversation grows, the cache can still move
to system RAM.

## 0.1.0

The first public alpha lets you run models locally from the terminal
with `vulformer-cli` or in a browser with `vulformer-server`. The browser
includes Chat, Translate and a Status page for monitoring speed and
memory use. The server can spread a model across multiple Vulkan GPUs
and move parts of the attention cache to system RAM as GPU memory fills.
