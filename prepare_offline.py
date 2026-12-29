"""Create a portable source archive for the default build and installed smoke tests."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile


def inputs(source, root):
    def read(path):
        return source.extractfile(f"{root}/{path}").read().decode()

    # Use the exact pins from the release being prepared, including both
    # shader tools even when the connected host has newer system packages.
    native = {}
    for module in ("VulformerPinnedSources", "VulformerVulkanHeaders"):
        for name, repo, revision, digest in re.findall(
            r"vulformer_require_pinned_source\(([\w-]+)\s+\S+\s+\S+\s+(\S+)\s+"
            r"([a-f0-9]{40})\s+([a-f0-9]{64})", read(f"cmake/{module}.cmake")
        ):
            native[name] = (f"https://codeload.github.com/{repo}/legacy.tar.gz/{revision}", digest)
    for module in ("VulformerReferenceHttp", "VulformerReferenceUrl", "VulformerGlslang"):
        for block in read(f"cmake/{module}.cmake").split("DOWNLOAD_COMMAND")[1:]:
            args = block.split("download_native_dependency.cmake")[0]
            name = re.search(r'-DDEPENDENCY_NAME=([\w-]+)', args)
            url = re.search(r'-DURL=(https://[^"]+)"', args)
            digest = re.search(r'-DSHA256=([a-f0-9]{64})"', args)
            if url and digest:
                native[name[1] if name else "glslang"] = (url[1], digest[1])
    required = {"ada", "brotli", "cpp-httplib", "curl", "glslang", "nlohmann-json",
                "pcre2", "sljit", "templarity", "tlfloat", "vulkan-headers"}
    if set(native) != required:
        raise ValueError("Unexpected dependency list. Check the release version.")
    files = {name + ".tar.gz": value for name, value in native.items()}
    models = re.findall(
        r'\|tinygemma4text3m/([^|]+)\|([a-f0-9]{64})\|[0-9]+\|(https://[^"]+)"',
        read("tests/smoke/ModelAssets.cmake"))
    if {name for name, _, _ in models} != {"config.json", "generation_config.json",
                                          "model.safetensors", "tokenizer.json", "tokenizer_config.json"}:
        raise ValueError("Incomplete Gemma 4 smoke model manifest")
    for _, digest, url in models:
        files["models/" + digest] = (url, digest)
    return files


def fetch(cache, name, url, digest):
    path = cache / name
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    print("Fetching", url.rsplit("/", 1)[-1], flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        download = Path(tmp) / "download"
        subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location",
                        "--proto", "=https", "--retry", "2", "--output", download, url], check=True)
        if hashlib.sha256(download.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}")
        download.replace(path)
    return path


def package(archive, cache):
    if not archive.name.endswith(".tar.gz"):
        raise ValueError("Expected a release .tar.gz file")
    output = archive.with_name(archive.name.removesuffix(".tar.gz") + "-offline.tar.gz")
    with tarfile.open(archive, "r:gz") as source:
        members = source.getmembers()
        root = members[0].name.split("/")[0]
        if not re.fullmatch(r"vulformer-inference-[\w.-]+", root):
            raise ValueError("Expected the original Vulformer source archive")
        for item in members:
            path = Path(item.name)
            if (not (item.isfile() or item.isdir()) or ".." in path.parts
                    or path.parts[0] != root or path.parts[1:3] == ("external", "downloads")):
                raise ValueError("Use the original release archive without a download cache")
        pins = inputs(source, root)
        for name, (url, digest) in pins.items():
            fetch(cache, name, url, digest)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            result = Path(tmp) / output.name
            with result.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
                with tarfile.open(fileobj=stream, mode="w|") as dest:
                    for item in members:
                        dest.addfile(item, source.extractfile(item) if item.isfile() else None)
                    for name, (_, digest) in sorted(pins.items()):
                        data = (cache / name).read_bytes()
                        if hashlib.sha256(data).hexdigest() != digest:
                            raise ValueError(f"Cache changed for {name}")
                        item = tarfile.TarInfo(f"{root}/external/downloads/{name}")
                        item.size = len(data)
                        item.mtime = members[0].mtime
                        dest.addfile(item, io.BytesIO(data))
            result.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original release tar.gz")
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parent / "external/downloads")
    args = parser.parse_args()
    print(package(args.archive, args.cache))
