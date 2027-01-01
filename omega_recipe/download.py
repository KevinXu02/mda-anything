"""Download one or more released readouts and check against this revision."""

import argparse
from hashlib import sha256
from pathlib import Path

from huggingface_hub import hf_hub_download

REVISION = "62ea446a49a0691405319d0d64dc698cdc32262e"
CHECKSUMS = {
    "heads/omega.safetensors": "c40c63f8908ec0003e1d204e8e19f51f3fd10dd9f037f0e5f3a7641411e59c17",
    "heads/loopmap.safetensors": "8d09e0b6ef559eb52df36f348159684e8f1642262504160c13c7224c88842a77",
    "heads/dp2.safetensors": "bcab1e7cd76797dd28ade70a634f1868a9bff0749b7c550e59c9ebdc589d8b61",
}
REPO = "KevinXu02/four-depth-heads"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbones", nargs="+", choices=["omega", "loopmap", "dp2"])
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    for name in args.backbones:
        filename = f"heads/{name}.safetensors"
        path = Path(hf_hub_download(repo_id=REPO, filename=filename,
                                    local_dir=args.output, revision=REVISION))
        if sha256(path.read_bytes()).hexdigest() != CHECKSUMS[filename]:
            raise RuntimeError(f"Checksum mismatch for {filename}")
        print(path)


if __name__ == "__main__":
    main()
