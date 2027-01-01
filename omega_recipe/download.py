"""Download one or more released readouts from Hugging Face."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

REVISION = "62ea446a49a0691405319d0d64dc698cdc32262e"
REPO = "KevinXu02/four-depth-heads"


def fetch(name, directory=None):
    """Use the Hub cache unless a local output directory was requested."""
    path = hf_hub_download(
        repo_id=REPO, filename=f"heads/{name}.safetensors",
        local_dir=directory, revision=REVISION,
    )
    return Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbones", nargs="+", choices=["omega", "loopmap", "dp2"])
    parser.add_argument("--output", type=Path, default=Path("."))
    args = parser.parse_args()
    for name in args.backbones:
        print(fetch(name, args.output))


if __name__ == "__main__":
    main()
