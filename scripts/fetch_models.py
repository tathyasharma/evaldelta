"""Download the open models used in the experiments into models/.

GGUF files come from Docker Hub's public `ai/` namespace and are checked against
their pinned SHA-256 digest. Qwen2.5 is published there as F16, so it is
quantised to Q8_0 locally. Needs llama-cpp-python for that step.
"""

import hashlib
import io
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path

MODELS = {
    "smollm2-360m": (
        "ai/smollm2", "fcb111da119fa42ab856d491088a844b290579e9810bd0792252297d8c6cd7a8"),
    "llama3.2-1b": (
        "ai/llama3.2", "d09a21b91cf510e0a71724bf0d3427bf91189b0efa6372d182e8d42d40a7b9d8"),
    "qwen2.5-0.5b-f16": (
        "ai/qwen2.5", "f1ad9d1174ce6ab47b584d522634c47e411b75bffdffd9a4e106e21e882392e5"),
}
MINILM = "https://chroma-onnx-models.s3.amazonaws.com/all-MiniLM-L6-v2/onnx.tar.gz"
OUT = Path("models")


class DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """The registry redirects to a CDN, which must not receive the registry token."""

    def redirect_request(self, *args):
        request = super().redirect_request(*args)
        request.remove_header("Authorization")
        return request


def pull(repo: str, digest: str, target: Path) -> None:
    auth = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
    with urllib.request.urlopen(auth) as response:
        token = json.load(response)["token"]
    request = urllib.request.Request(
        f"https://registry-1.docker.io/v2/{repo}/blobs/sha256:{digest}",
        headers={"Authorization": f"Bearer {token}"},
    )
    sha, partial = hashlib.sha256(), target.with_suffix(".part")
    opener = urllib.request.build_opener(DropAuthOnRedirect)
    with opener.open(request) as response, open(partial, "wb") as f:
        while block := response.read(1 << 20):
            f.write(block)
            sha.update(block)
    if sha.hexdigest() != digest:
        partial.unlink()
        raise RuntimeError(f"checksum mismatch for {target.name}")
    partial.rename(target)


def quantise_q8(source: Path, target: Path) -> None:
    import llama_cpp

    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = llama_cpp.LLAMA_FTYPE_MOSTLY_Q8_0
    if llama_cpp.llama_model_quantize(str(source).encode(), str(target).encode(), params):
        raise RuntimeError("quantisation failed")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, (repo, digest) in MODELS.items():
        if not (OUT / f"{name}.gguf").exists():
            print("downloading", name)
            pull(repo, digest, OUT / f"{name}.gguf")
    if not (OUT / "qwen2.5-0.5b.gguf").exists():
        quantise_q8(OUT / "qwen2.5-0.5b-f16.gguf", OUT / "qwen2.5-0.5b.gguf")

    minilm = OUT / "minilm"
    if not (minilm / "model.onnx").exists():
        print("downloading MiniLM")
        minilm.mkdir(exist_ok=True)
        with urllib.request.urlopen(MINILM) as response:
            archive = tarfile.open(fileobj=io.BytesIO(response.read()))
        for name in ("model.onnx", "tokenizer.json"):
            with archive.extractfile(f"onnx/{name}") as source, open(minilm / name, "wb") as f:
                shutil.copyfileobj(source, f)


if __name__ == "__main__":
    main()
