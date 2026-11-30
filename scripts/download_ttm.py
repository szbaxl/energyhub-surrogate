"""Download a pinned, public official TTM snapshot without browser interaction."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

MODEL = "ibm-granite/granite-timeseries-ttm-r2"
REVISION = "d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="vendor-cache/ttm")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ("config.json", "model.safetensors", "README.md"):
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        with urllib.request.urlopen(url, timeout=120) as response:
            content = response.read()
        (out/name).write_bytes(content)
        hashes[name] = hashlib.sha256(content).hexdigest()
        print(f"Downloaded {name}: {len(content)} bytes", flush=True)
    (out/"provenance.json").write_text(json.dumps({"model_id": MODEL, "revision": REVISION,
                                                   "license": "Apache-2.0", "sha256": hashes}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
