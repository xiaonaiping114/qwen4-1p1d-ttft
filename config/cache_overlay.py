"""Prepare a separate cache_config.py for both 009 and Wave 6 backends."""
import hashlib
import json
import sys
from pathlib import Path

CACHE = Path("vllm-ascend/vllm_ascend/models/qwen4_exp/cache_config.py")
REFERENCE = "efb2d79ff167c42db7b9cde09fcc4534efaa516fe7bb0997b3c574c12c260674"
REPLACEMENTS = (
    ("alignment = math.lcm(16, *dtype_sizes)",
     "alignment = math.lcm(512, *dtype_sizes)"),
    ("slot_backing_size = round_up(cursor, alignment)",
     "slot_backing_size = round_up(cursor, max(alignment, 4096))"),
)


def prepare(config, src):
    size = config.get("cache_alignment_bytes")
    if size is None:
        return ""
    if size != 4096:
        raise ValueError(f"Unsupported cache_alignment_bytes: {size}")
    base = src / CACHE
    text = base.read_text(encoding="utf-8")
    for before, after in REPLACEMENTS:
        if text.count(before) != 1 or after in text:
            raise ValueError(f"Incompatible base {base}, expected exactly one {before!r}")
        text = text.replace(before, after)
    compile(text, str(base), "exec")
    data = text.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    if digest != REFERENCE:
        print(f"Warning: cache source differs from 009 (SHA-256 {digest}). "
              "Verify the framework version before comparing results.", file=sys.stderr)
    out = src / "cache_config_009.py"
    if out.is_symlink():
        raise ValueError(f"Refusing symlink: {out}")
    if out.exists():
        if out.read_bytes() != data:
            raise ValueError(f"Conflicting overlay {out}. Use a fresh checkout.")
    else:
        with out.open("xb") as f:
            f.write(data)
    return f"type=bind,src={out},dst=/vllm-workspace/{CACHE},readonly"


if __name__ == "__main__":
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(prepare(cfg, Path(sys.argv[2])))
