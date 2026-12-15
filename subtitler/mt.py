"""The Hy-MT3 translator models: which file to get, and how to serve it.

The pipeline reaches the translator over HTTP (`BACKEND_URL`), so a bigger model is a
bigger GGUF, not a bigger install: its weights never enter this process.

`subtitler mt list` shows what exists; `subtitler mt get 30b` downloads it;
`subtitler mt serve 30b` starts llama-server with the flags a CPU-only box needs.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Gguf:
    name: str
    repo: str
    file: str
    gb: float          # download size
    ram: str           # what llama-server needs on top of that
    note: str

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/main/{self.file}"


# why these three and not the rest of the repo's list
MODELS: dict[str, Gguf] = {
    "7b": Gguf(
        "7b", "tencent/Hy-MT3-7B-GGUF", "Hy-MT3-7B-Q4_K_M.gguf", 5.1, "8GB",
        "fits any machine, decodes fast on CPU; the everyday one",
    ),
    "30b": Gguf(
        "30b", "tencent/Hy-MT3-30B-A3B-GGUF", "Hy-MT3-30B-A3B-Q4_K_M.gguf", 19.5, "26GB",
        "best quality: 30B MoE with 3B active params, ~10 tok/s on 8 CPU cores",
    ),
    "30b-iq2": Gguf(
        "30b-iq2", "tencent/Hy-MT3-30B-A3B-GGUF", "Hy-MT3-30B-A3B-IQ2.gguf", 13.1, "18GB",
        "the 30B when 26GB of RAM is not there; loses names and invented words",
    ),
}

# the package dir in the image, which is where docker-compose.yml mounts the host's
# ~/models/subtitler/hy-mt3: the same path on both sides
MODELS_DIR = str(Path(__file__).resolve().parent.parent / "models" / "hy-mt3")
DEFAULT_MODELS_DIR = Path(MODELS_DIR)

LLAMA_SERVER = os.environ.get("SUBTITLER_LLAMA_SERVER", "llama-server")

# Hy-MT3's card: 8192 tokens, far above the cues we send
CTX = int(os.environ.get("SUBTITLER_MT_CTX", 8192))


def get(name: str) -> Gguf:
    """Look a model up by name, listing the choices when it is not one."""
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(
            f"unknown translator model {name!r}; choose {', '.join(MODELS)}"
        ) from None


def models_dir() -> Path:
    return Path(os.environ.get("SUBTITLER_MT_MODELS_DIR") or MODELS_DIR)


def path(name: str) -> Path:
    return models_dir() / get(name).file


def present(name: str) -> bool:
    return path(name).is_file()


def hf_cli() -> str:
    """The `hf` download tool, next to this interpreter if not on PATH."""
    return shutil.which("hf") or str(Path(sys.executable).parent / "hf")


def download(name: str, dest: Path | None = None) -> list[str]:
    """The `hf download` command that fetches one model (needs HF_HUB proxy env)."""
    m = get(name)
    return [
        hf_cli(), "download", m.repo, m.file,
        "--local-dir", str(dest or models_dir()),
    ]


def serve(name: str, port: int = 9931, threads: int = 0, gpu: bool = False) -> list[str]:
    """The llama-server command for one model.

    `-ngl 0` keeps every layer on the CPU: this box has no GPU visible to the
    container, and a GPU that is not there is a startup error, not a fallback.
    `--jinja` is what renders Hy-MT3's chat template, which the pipeline's prompt
    assumes (see subtitler/translate.py).
    """
    threads = threads or os.cpu_count() or 4
    return [
        LLAMA_SERVER,
        "-m", str(path(name)),
        "--jinja",
        "-ngl", "999" if gpu else "0",
        "-c", str(CTX),
        "-np", "2",                    # the pipeline asks for one cue at a time; two is enough
        "--host", "127.0.0.1",
        "--port", str(port),
        "-t", str(threads),
        "--threads-batch", str(threads),
    ]


def summary(name: str) -> str:
    m = get(name)
    state = "on disk" if present(name) else "not downloaded"
    return (f"{name:<8} {m.gb:>5.1f}GB  {m.ram:<6} {state:<14} {m.note}")
