"""Exercise the installed CLI, HTTP response and Web UI with a compact model."""

import argparse
import io
import json
import zipfile
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen


def wait_for_server(process, log):
    deadline = time.monotonic() + 30
    while process.poll() is None and time.monotonic() < deadline:
        for line in log.read_text().splitlines():
            if line.startswith("{") and '"ready":true' in line:
                ready = json.loads(line)
                return f"http://127.0.0.1:{ready['port']}"
        time.sleep(0.05)
    raise RuntimeError("Installed Chat did not become ready.\n" + log.read_text())


def verify_web(endpoint):
    assets = {
        "text/html": ["/", "/status"],
        "text/javascript": ["/app-shell.js", "/app.js", "/translation-view.js",
                            "/translation-core.js", "/status.js", "/responses-client.js"],
        "text/css": ["/styles.css", "/status.css"],
    }
    for mime, paths in assets.items():
        for path in paths:
            with urlopen(endpoint + path, timeout=10) as response:
                body = response.read()
                if response.headers.get_content_type() != mime or not body.strip():
                    raise RuntimeError(f"Missing or invalid Web asset {path}")
                if mime == "text/html" and b"<!doctype html" not in body.lower():
                    raise RuntimeError(f"Invalid HTML at {path}")


def verify_status(endpoint):
    with urlopen(endpoint + "/vulformer/v1/status", timeout=10) as response:
        status = json.load(response)
        if status["schema"] != "vulformer.status.v2" or not status["diagnostic_logging"]["enabled"]:
            raise RuntimeError("Status did not report diagnostic logging")
    with urlopen(endpoint + "/vulformer/v1/throughput/stream", timeout=10) as stream:
        if stream.headers.get_content_type() != "text/event-stream":
            raise RuntimeError("Expected a throughput event stream")
        previous = None
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            line = stream.readline()
            if not line:
                raise RuntimeError("Throughput stream ended early")
            if not line.startswith(b"data: "):
                continue
            windows = json.loads(line[6:])
            if not 1 <= len(windows) <= 30:
                raise RuntimeError("Invalid throughput history length")
            if previous is not None:
                current = windows[0]["source"]
                if (current["epoch"] != previous["epoch"] or
                        int(current["sequence"]) != int(previous["sequence"]) + 1 or
                        current["captured_monotonic_ms"] != previous["captured_monotonic_ms"] + 1000):
                    raise RuntimeError("Throughput did not advance by one engine window")
                break
            previous = windows[-1]["source"]
        else:
            raise RuntimeError("No throughput update received")
    with urlopen(endpoint + "/vulformer/v1/diagnostic-bundle/current", timeout=15) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as bundle:
            required = {"system.json", "startup.log", "runtime.log"}
            if not required.issubset(bundle.namelist()) or bundle.testzip() is not None:
                raise RuntimeError("Incomplete or corrupt diagnostic bundle")
            system = json.loads(bundle.read("system.json"))
            # A public tarball must identify the same release in the Web
            # application and the C library, even when built without Git.
            version = Path(__file__).resolve().parents[2] / "VERSION"
            if version.is_file():
                tag = version.read_text(encoding="ascii").strip()
                build = system["build"]
                if (build["release_version"] != tag or
                        "v" + build["version"] != tag):
                    raise RuntimeError(
                        f"Expected {tag}, got release {build['release_version']} "
                        f"and library {build['version']}")


def verify_chat(endpoint):
    with urlopen(endpoint + "/api/chat/info", timeout=5) as response:
        model = json.load(response)["modelKey"]
    request = Request(
        endpoint + "/v1/responses",
        data=json.dumps({"model": model, "input": "Say hello.", "max_output_tokens": 4}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=15) as response:
        reply = json.load(response)
    if reply.get("usage", {}).get("output_tokens", 0) < 1:
        raise RuntimeError("Installed Chat produced no output tokens.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--edition", choices=("OSS", "ENTERPRISE"), default="OSS")
    parser.add_argument("--kv-storage", choices=["f32", "q10", "q8", "q4"], default="f32")
    parser.add_argument("--logit-tolerance", default="auto")
    parser.add_argument("--chat", action="store_true")
    args = parser.parse_args()
    if args.device == "auto":
        listing = subprocess.run([args.bin / "vulformer-server", "--help"],
                                 text=True, capture_output=True, check=True, timeout=30)
        devices = re.findall(r"^ +([dio]vulkan:[0-9]+) +", listing.stdout, re.MULTILINE)
        if not devices:
            raise RuntimeError("No Vulkan device found. Check the Vulkan driver or build with "
                               "-DVULFORMER_ENABLE_VULKAN=OFF for CPU only.")
        args.device = min(devices, key=lambda name: "dio".index(name[0]))
        print("Selected Vulkan device", args.device)
    backend = "cpu" if args.device == "cpu" else "vulkan"
    execution = ["--execution-backend", backend, "--device", args.device, "--threads", "2"]

    fixture = Path(__file__).with_name("fixtures") / f"{args.case}.json"
    expected = json.loads(fixture.read_text())
    tolerance = args.logit_tolerance
    if tolerance == "auto":
        if args.kv_storage == "f32":
            tolerance = "0.001"
        else:
            limits = json.loads(Path(__file__).with_name("kv_tolerances.json").read_text())
            tolerance = str(limits[args.case][args.kv_storage])
    cli_gpu_args = [] if backend == "cpu" else ["--gpu-memory-mib", "128"]
    with tempfile.TemporaryDirectory() as temporary:
        def verify(path, should_pass):
            result = subprocess.run(
                [args.bin / "vulformer-cli", "-m", args.model, "--verify-logits", path,
                 "--kv-storage", args.kv_storage, "--logit-tolerance", tolerance,
                 *execution, *cli_gpu_args], capture_output=True, text=True, timeout=120)
            if result.returncode != (0 if should_pass else 1):
                raise RuntimeError(f"CLI verification exited with {result.returncode}.\n"
                                   + result.stdout + result.stderr)
            report = json.loads(result.stdout)
            if report["passed"] != should_pass or report["steps"] != len(expected["top3"]):
                raise RuntimeError(f"Unexpected verification report {report}")
            return report

        report = verify(fixture, True)
        print(args.case, args.kv_storage, report)
        if args.case == "gemma4" and backend == "cpu" and args.kv_storage == "f32":
            # Changing just the third logit must fail even with identical teacher tokens.
            damaged = Path(temporary) / "damaged.json"
            expected["top3"][-1][2][1] -= 1 + float(tolerance)
            damaged.write_text(json.dumps(expected))
            if verify(damaged, False)["worst_step"] != len(expected["top3"]) - 1:
                raise RuntimeError("CLI did not locate the damaged final step")
        if not args.chat:
            return

        log = Path(temporary) / "chat.log"
        with log.open("wb") as output:
            server = subprocess.Popen(
                [args.bin / "vulformer-server", "--model", args.model,
                 "--log-dir", Path(temporary) / "logs", "--loglevel", "3",
                 "--host", "127.0.0.1", "--port", "0", "--max-tokens", "64", *execution],
                stdout=output, stderr=subprocess.STDOUT,
            )
            try:
                endpoint = wait_for_server(server, log)
                verify_web(endpoint)
                verify_chat(endpoint)
                verify_status(endpoint)
            finally:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait()
            if server.returncode != 0:
                raise RuntimeError("Installed Chat exited unexpectedly.\n" + log.read_text())
            edition_label = "Enterprise " if args.edition == "ENTERPRISE" else ""
            if f"Vulformer {edition_label}Chat is ready." not in log.read_text().splitlines():
                raise RuntimeError("Installed Chat displayed an unexpected edition.\n" + log.read_text())


if __name__ == "__main__":
    main()
