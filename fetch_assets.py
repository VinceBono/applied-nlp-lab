"""Fetch and verify public benchmark assets into ignored local directories."""

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from clinc150 import ARCHIVE_SHA256, DATA_URL

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL_FILES = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
}
DATA_PATH = Path("assets/clinc150.zip")
ENCODER_PATH = Path("assets/all-MiniLM-L6-v2")


def verify_file(path: Path, expected: str) -> None:
    with path.open("rb") as source:
        actual = hashlib.file_digest(source, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def fetch_file(url: str, path: Path, expected: str) -> None:
    if path.exists():
        verify_file(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
        try:
            request = Request(url, headers={"User-Agent": "VinceBono-applied-nlp-lab"})
            with urlopen(request, timeout=120) as source:
                shutil.copyfileobj(source, target)
            target.close()
            verify_file(temporary, expected)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def verify_encoder(path: Path) -> None:
    for name, sha in MODEL_FILES.items():
        verify_file(path / name, sha)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model-dir", type=Path, default=ENCODER_PATH)
    parser.add_argument(
        "--encoder", action="store_true", help="Also fetch the pinned MiniLM model."
    )
    args = parser.parse_args()
    fetch_file(DATA_URL, args.data, ARCHIVE_SHA256)
    if args.encoder:
        for name, sha in MODEL_FILES.items():
            url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}"
            fetch_file(url, args.model_dir / name, sha)
    print("Verified CLINC150 archive" + (" and MiniLM encoder." if args.encoder else "."))


if __name__ == "__main__":
    main()
