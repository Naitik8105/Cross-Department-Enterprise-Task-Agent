"""Install the pinned SmolLM2 files. All subsequent inference runs offline."""
import hashlib
from pathlib import Path
from urllib.request import urlopen
import tempfile

DEST = Path(__file__).resolve().parents[1] / "models" / "smollm2"
BASE = "https://huggingface.co/onnx-community/SmolLM2-135M-Instruct-ONNX/resolve/b8a5c0f183b78c55955a5364f610c36668b5e681/"
FILES = {
    "onnx/model_int8.onnx": "0fab87142e3eb1fcacb881f8282e7473e62ad66920c347b81f088da6fda2da37",
    "tokenizer.json": "7d27c493c729a66ecefc837280b05d948b1ed50d130eebdbf911b1b36cf38ed7",
    "config.json": "88f5d2bbac13e61d28787184fa1aa13b7f81f7bda7c3869ece8a8930c27cc5ed",
}


def fetch():
    DEST.mkdir(parents=True, exist_ok=True)
    for remote, digest in FILES.items():
        target = DEST / Path(remote).name
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == digest:
            continue
        with tempfile.NamedTemporaryFile(dir=DEST, delete=False) as temp:
            stage = Path(temp.name)
        try:
            with urlopen(BASE + remote, timeout=120) as source, stage.open("wb") as out:
                while chunk := source.read(1024 * 1024):
                    out.write(chunk)
            if hashlib.sha256(stage.read_bytes()).hexdigest() != digest:
                raise ValueError("Model checksum mismatch for " + remote)
            stage.replace(target)
        finally:
            stage.unlink(missing_ok=True)


if __name__ == "__main__":
    fetch()
    print("Local model verified.")

