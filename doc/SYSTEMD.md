# Running vulformer-server with systemd

Use a user service to run the server under the same account that can
already load the model and access the GPU from a terminal. The example
listens only on localhost and starts with your user session.

## Check the installation

This example assumes an install prefix of `$HOME/vulformer/install`.
Adjust the paths and GPU selector to match your installation. Keep the
installed runtime files alongside the executable. Check the device list
before starting the service.

```sh
"$HOME/vulformer/install/bin/vulformer-server" --help
mkdir -p "$HOME/.config/systemd/user" "$HOME/.cache/vulformer"
```

## Create the user service

Save the following as `~/.config/systemd/user/vulformer.service`.
In the unit, `%h` expands to your home directory. Run the server in the
foreground. systemd handles its lifetime and collects its output.

```ini
[Unit]
Description=Vulformer inference server

[Service]
Type=exec
ExecStart=%h/vulformer/install/bin/vulformer-server \
    --model %h/models/gemma-4-12b-it-qat-q4_0.gguf \
    --device dvulkan:0 --host 127.0.0.1 --port 8080 \
    --startup-cache-dir %h/.cache/vulformer \
    --log - --loglevel 1
StandardOutput=journal
StandardError=journal
KillMode=mixed

[Install]
WantedBy=default.target
```

Keep [`KillMode=mixed`](https://www.freedesktop.org/software/systemd/man/latest/systemd.kill.html#KillMode=).
On stop, systemd first sends SIGTERM to the server. The server can then
shut down its Templarity renderer itself. The default group-wide SIGTERM
can end the renderer too early and produce
`Templarity renderer cleanup did not complete cleanly`. With mixed mode,
systemd forcibly removes remaining processes when the main process exits
or the stop timeout expires.

## Start and inspect

```sh
systemctl --user daemon-reload
systemctl --user enable --now vulformer.service
systemctl --user status vulformer.service
journalctl --user -u vulformer.service -f
```

An active process may still be loading weights. Wait for the ready message
and open <http://127.0.0.1:8080/>. Press Ctrl+C to leave the journal viewer.
Use `systemctl --user stop vulformer.service` to stop the server.
The local **Status** page can also shut down the process. If you add
`Restart=always`, systemd will start it again after a browser shutdown.
After editing the unit, run `systemctl --user daemon-reload` and
`systemctl --user restart vulformer.service`. To also disable automatic
startup, run `systemctl --user disable --now vulformer.service`.

## Choose a diagnostic destination

The example uses `--log -` to send application diagnostics to the journal.
Direct stderr messages, including driver messages, also reach the journal.
For a downloadable diagnostic ZIP in **Status**, replace the last line of
the ExecStart command with the following line.

```ini
    --log-dir %h/vulformer-logs --loglevel 3 --check all --trace all
```

This keeps bounded files and the previous abnormal run. Direct stderr
messages remain in the journal. Use only one of `--log` and `--log-dir`.
Detailed tracing can produce large logs and affect performance.
