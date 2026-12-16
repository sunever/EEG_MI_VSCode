"""Install the pinned team's 160 Hz source files, excluding their results and data."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
URL = (
    "https://raw.githubusercontent.com/sunever/EEG_MI_VSCode/"
    "d76a33ec63064452174033dd027c35bf35ba53f3/EEGMI_SCLDGN_VSCode.zip"
)
DIGEST = "484ff7b62b188e9c2ad99ef5ea16136a5f75f8f85ec1f7378167752793c4bf00"
FILES = [
    "NOTICE.md",
    "docs/PAPER_ADAPTATION.md",
    "download_dataset.py",
    "train.py",
    "evaluate.py",
    "configs/full.json",
    "configs/release_assets.json",
    "eegmi/__init__.py",
    "eegmi/data.py",
    "eegmi/models.py",
    "eegmi/losses.py",
    "eegmi/experiment.py",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use an already downloaded ZIP")
    args = parser.parse_args()
    if args.archive:
        data = args.archive.read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            data = response.read()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected archive SHA-256. Check the source and revision.")
    with ZipFile(BytesIO(data)) as archive:
        for name in FILES:
            target = ROOT / "upstream" / name
            content = archive.read("EEGMI_SCLDGN/" + name)
            if target.exists():
                if target.read_bytes() != content:
                    raise FileExistsError(f"Local edits in {target}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    print("Source verified. Run python upstream/download_dataset.py next.")


if __name__ == "__main__":
    main()
