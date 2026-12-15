"""Select the proxy and its flags using both backend configurations."""
import json
import sys


def args(cfg):
    p, d = cfg["prefill"], cfg["decode"]
    for key in ("RSI_PD_SKIP_DECODE_MM", "RSI_REUSE_PREFILLED_TOKENS"):
        if p["env"].get(key, "0") != d["env"].get(key, "0"):
            raise ValueError(f"Backend mismatch for {key}")
    flags = []
    if p["env"].get("RSI_PD_SKIP_DECODE_MM") == "1":
        flags.append("--strip-d-messages")
    if p["env"].get("RSI_REUSE_PREFILLED_TOKENS") == "1":
        flags.append("--reuse-prefilled-tokens")
    return flags


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        print(" ".join(args(json.load(f))))
