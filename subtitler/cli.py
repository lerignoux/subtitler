"""subtitler CLI."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import (AUDIO_LANGS, COHERE_MODELS, DEFAULT_MODEL, MODELS, SUB_LANGS,
                     cuda_status, detect_device, stt_models)
from .translate import is_served, ready as translator_ready
from .translate import model_id as translator_id
from .transcribe import cohere_ready, default_model

SUBCOMMANDS = {"serve", "info", "mt"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="subtitler",
        description="Local video/audio -> subtitles (SRT/VTT/JSON) or burned-in captions.",
    )
    p.add_argument("inputs", nargs="*", help="video or audio files")
    p.add_argument("-o", "--out", default=None, help="output dir (default: next to input)")
    p.add_argument("-m", "--model", default=default_model(),
                   choices=[m["model"] for m in stt_models()],
                   help=f"STT model: a Cohere Transcribe 2 name (recommended: "
                        f"{', '.join(COHERE_MODELS)}), or a whisper size "
                        f"({', '.join(MODELS)}); default {default_model()}")
    p.add_argument("-l", "--language", default="auto", choices=AUDIO_LANGS,
                   help="spoken language (default auto-detect)")
    p.add_argument("-s", "--sub-lang", default=None, choices=SUB_LANGS,
                   help="subtitle language (default: same as audio)")
    p.add_argument("-f", "--format", default="srt",
                   help="comma separated: srt,vtt,json (default srt)")
    p.add_argument("--burn", action="store_true", help="burn subtitles into the video")
    p.add_argument("--mux", action="store_true", help="mux the subtitles into a copy of the video (no re-encode)")
    p.add_argument("--server", default=None, metavar="URL",
                   help="use a running subtitler server for STT: extracts the audio locally, "
                        "uploads only that, then muxes/burns locally (for files too big for the browser)")
    p.add_argument("--device", default=None, choices=["cuda", "cpu"])
    p.add_argument("--compute-type", default=None,
                   choices=["float16", "bfloat16", "int8", "int8_float16", "float32"])
    p.add_argument("--beam-size", type=int, default=5)
    p.add_argument("--no-vad", action="store_true", help="disable voice activity detection")
    p.add_argument("--keep-audio", action="store_true", help="keep the extracted wav")
    p.add_argument("--mt-model", default=None, metavar="ID",
                   help="translator for non-verbatim output (default: the model in config.py)")
    p.add_argument("--mt-server", default=None, metavar="URL",
                   help="translate with a model served elsewhere: an OpenAI-compatible "
                        "endpoint (llama.cpp's llama-server, vLLM) serving e.g. Hy-MT3")
    p.add_argument("--mt-context", type=int, default=None, metavar="N",
                   help="cues before/after each cue that the translator sees (default 2)")
    p.add_argument("--mt-glossary", default=None, metavar="FILE",
                   help="file of `term<TAB>translation` lines the translator is told to "
                        "use (names the smaller sizes hear as syllables)")
    p.add_argument("--json", action="store_true", help="print the result as JSON")
    return p


def serve_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="subtitler serve", description="run the web app + API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--jobs-dir", default="jobs")
    return p


def mt_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="subtitler mt",
        description="the Hy-MT3 translator served over HTTP: pick a model, get it, serve it",
    )
    sub = p.add_subparsers(dest="mt_cmd", metavar="CMD")
    sub.add_parser("list", help="what models there are and which are on disk")
    get = sub.add_parser("get", help="download one model's GGUF")
    get.add_argument("name", metavar="NAME")
    get.add_argument("--dest", default=None, help="where the GGUF goes (default: the models dir)")
    serve = sub.add_parser("serve", help="run llama-server for one model")
    serve.add_argument("name", metavar="NAME")
    serve.add_argument("--port", type=int, default=8083)
    serve.add_argument("--threads", type=int, default=0, help="CPU threads (default: all)")
    serve.add_argument("--gpu", action="store_true", help="offload every layer to the GPU")
    serve.add_argument("--print", action="store_true", help="print the command, do not run it")
    return p


def _mt(argv: list[str]) -> int:
    """`subtitler mt list|get|serve` — see subtitler/mt.py."""
    from . import mt

    args = mt_parser().parse_args(argv or ["list"])
    cmd = getattr(args, "mt_cmd", None) or "list"
    try:
        return _mt_cmd(args, cmd, mt)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return 2
    except FileNotFoundError as e:
        print(f"{e}: install the downloader with `uv pip install huggingface_hub`", file=sys.stderr)
        return 1


def _mt_cmd(args, cmd: str, mt) -> int:
    import shlex
    import subprocess

    if cmd == "list":
        print(f"models dir: {mt.models_dir()}")
        for name in mt.MODELS:
            print("  " + mt.summary(name))
        print(f"serve with: subtitler mt serve NAME --port 8083")
        return 0
    if cmd == "get":
        cmd = mt.download(args.name, Path(args.dest) if args.dest else None)
        print(" ".join(cmd))
        return subprocess.call(cmd)
    if cmd == "serve":
        if not args.print and not mt.present(args.name):
            print(f"{mt.path(args.name)} is not there; run: subtitler mt get {args.name}",
                  file=sys.stderr)
            return 1
        cmd = mt.serve(args.name, args.port, args.threads, args.gpu)
        if args.print:
            print(shlex.join(cmd))
            return 0
        print(" ".join(cmd))
        return subprocess.call(cmd)
    return 1


def _progress(done: float, total: float) -> None:
    if total <= 0:
        return
    pct = min(100.0, 100.0 * done / total)
    bar = "#" * int(pct // 3)
    sys.stdout.write(f"\r  [{bar:<33}] {pct:5.1f}%  ")
    sys.stdout.flush()


def _progress_job(job: dict) -> None:
    pct = float(job.get("progress", 0.0))
    bar = "#" * int(pct // 3)
    sys.stdout.write(f"\r  [{bar:<33}] {pct:5.1f}%  {job.get('message', ''):<38}")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if argv and argv[0] == "serve":
        args = serve_parser().parse_args(argv[1:])
        from .api import run_server

        run_server(args.host, args.port, args.jobs_dir)
        return 0

    if argv and argv[0] == "mt":
        return _mt(argv[1:])

    if argv and argv[0] == "info":
        dev, ct = detect_device()
        translator_state = ("served and reachable" if is_served() and translator_ready()
                            else "served, not reachable" if is_served()
                            else "weights cached" if translator_ready()
                            else "weights not downloaded")
        print(f"device: {dev}/{ct}")
        gpu_ok, gpu_reason = cuda_status()
        if not gpu_ok:
            print(f"  gpu: {gpu_reason}")
        print("models:")
        from . import mt
        from .mt import models_dir
        from .transcribe import weights_dir

        for m in stt_models():
            mark = " (default)" if m["model"] == default_model() else ""
            print(f"  {m['model']:<28} {m['engine']:<7} {m['why']}{mark}")
        from .transcribe import stt_backend_status

        ok, why = stt_backend_status()
        print(f"  stt deps: {why}" if ok else f"  stt deps: {why}")
        if not cohere_ready():
            from .transcribe import transformers_version

            print(f"  note: no cohere_asr_v2 in transformers "
                  f"{transformers_version()} — the cohere Engines above are listed "
                  "but cannot run (the 5.27 release has the model type; this image "
                  "has an older transformers, or one that cannot be imported)")
        print(f"  weights in: {weights_dir()} (set HF_HOME to move them)")
        print(f"audio languages: {', '.join(AUDIO_LANGS)}")
        print(f"subtitle languages: {', '.join(SUB_LANGS)}")
        print(f"translator: {translator_id()} ({translator_state})")

        print(f"  served models ({models_dir()}):")
        for name in mt.MODELS:
            print(f"    {mt.summary(name)}")
        return 0

    args = build_parser().parse_args(argv)
    if not args.inputs:
        build_parser().print_help()
        return 1

    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    inputs = [Path(p) for p in args.inputs]
    missing = [p for p in inputs if not p.exists()]
    if missing:
        print(f"not found: {', '.join(map(str, missing))}", file=sys.stderr)
        return 1

    from .pipeline import run

    results = []
    for i, src in enumerate(inputs):
        if not args.json:
            print(f"[{i + 1}/{len(inputs)}] {src.name}")
        try:
            if args.server:
                from .remote import process as remote_process

                res = remote_process(
                    src, server=args.server, out_dir=args.out, model=args.model,
                    audio_lang=args.language, sub_lang=args.sub_lang, formats=formats,
                    burn_in=args.burn, mux=args.mux, keep_audio=args.keep_audio,
                    progress=None if args.json else _progress_job,
                )
            else:
                res = run(
                    src, out_dir=args.out, model=args.model, audio_lang=args.language,
                    sub_lang=args.sub_lang, formats=formats, burn_in=args.burn, mux=args.mux,
                    device=args.device, compute_type=args.compute_type,
                    beam_size=args.beam_size, vad=not args.no_vad,
                    keep_audio=args.keep_audio,
                    translate_model=args.mt_model, translate_context=args.mt_context,
                    translate_server=args.mt_server,
                    translate_glossary=args.mt_glossary,
                    progress=None if args.json else _progress,
                    stage=None if args.json else (lambda msg: print(f"  {msg}...")),
                )
        except Exception as e:
            if not args.json:
                print(f"\n  ERROR: {e}", file=sys.stderr)
            results.append({"source": str(src), "error": str(e)})
            continue

        if not args.json:
            print()
            print(f"  audio: {res.language} ({res.language_probability:.0%})"
                  f"  subtitles: {res.subtitle_language}"
                  f"  {res.duration:.1f}s in {res.elapsed:.1f}s on {res.device}")
            for fmt, path in res.files.items():
                print(f"  {fmt:<5} -> {path}")
            if res.burned:
                print(f"  burned-> {res.burned}")
            if res.muxed:
                print(f"  muxed -> {res.muxed}")
        results.append(res.as_dict())

    if args.json:
        import json

        print(json.dumps(results if len(results) > 1 else results[0], ensure_ascii=False, indent=2))

    return 0 if all("error" not in r for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
