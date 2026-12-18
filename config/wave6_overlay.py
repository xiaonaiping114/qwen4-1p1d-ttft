"""Build the Wave 6 framework files in isolation and list Docker bind mounts."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

PATCH = Path(__file__).resolve().parents[1] / "patches/wave6/framework.patch"


def targets(patch):
    files = re.findall(r"^\+\+\+ b/(\S+)$", patch, re.MULTILINE)
    if not files or len(files) != len(set(files)):
        raise ValueError("Empty or duplicate Wave 6 patch targets")
    for name in files:
        if not re.fullmatch(r"(?:vllm/vllm|vllm-ascend/vllm_ascend)(?:/[\w-]+)+\.py", name):
            raise ValueError(f"Unexpected Wave 6 path: {name}")
    return files


def prepare(src):
    # setup.sh owns this fresh temporary directory. Never patch BASE_SRC.
    dest = src / "wave6"
    dest.mkdir()
    patch = PATCH.read_bytes()
    files = targets(patch.decode("utf-8"))
    for name in files:
        source = src / name
        if not source.is_file():
            raise FileNotFoundError(f"Wave 6 requires {name}. Check IMAGE or BASE_SRC.")
        out = dest / name
        out.parent.mkdir(parents=True, exist_ok=True)
        # Some upstream files use CRLF, while the experiment used LF.
        out.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run(
        ["git", "apply", "--no-index", "--whitespace=nowarn", "-"],
        input=patch, cwd=dest, check=True,
        env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(src.resolve())),
    )
    (dest / "patch.sha256").write_text(hashlib.sha256(patch).hexdigest())


def mounts(cfg, src):
    version = cfg.get("framework_overlay")
    if version is None:
        if cfg.get("decode", {}).get("env", {}).get("RSI_W6_FUSED_DISPATCH") == "1":
            raise ValueError("Wave 6 dispatch needs framework_overlay=wave6")
        return []
    if version != "wave6" or cfg.get("cache_alignment_bytes") != 4096:
        raise ValueError("Expected Wave 6 with 4096-byte cache alignment")
    dest = src / "wave6"
    patch = PATCH.read_bytes()
    stamp = dest / "patch.sha256"
    if not stamp.is_file() or stamp.read_text() != hashlib.sha256(patch).hexdigest():
        raise ValueError("Missing or stale Wave 6 files. Run setup.sh in a fresh checkout.")
    result = []
    for name in targets(patch.decode("utf-8")):
        file = dest / name
        if not file.is_file():
            raise FileNotFoundError(file)
        result.append(f"type=bind,src={file},dst=/vllm-workspace/{name},readonly")
    return result


if __name__ == "__main__":
    mode, directory = sys.argv[1:]
    if mode == "--prepare":
        prepare(Path(directory))
    else:
        config = json.loads(Path(mode).read_text(encoding="utf-8"))
        for mount in mounts(config, Path(directory)):
            print(mount)
