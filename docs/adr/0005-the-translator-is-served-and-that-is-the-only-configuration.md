# The translator is served, and that is the only configuration

ADR 0003 kept both ways of reaching the translator — an in-process chat model and a
served one — because a machine with nothing installed still needed to translate
something. That turned out to be a configuration surface rather than a fallback:
`MT_BACKEND=hy-mt3|qwen` selected the address *and* the engine, so the word in `.env`
had to agree with the code baked in the image, and the two drifting apart is what
makes a container crash-loop or call a hostname that no longer exists.

llama.cpp's `llama-server` answers OpenAI-compatible `/v1/chat/completions`. A model
served some other way (vLLM, SGLang, another llama.cpp) is the same request, so the
in-process path is not a fallback, it is a second implementation of one prompt.

## Consequences

- One address, one name: `BACKEND_URL`, default `http://llama:9931` — the service
  `docker-compose.yml` names, on llama.cpp's own port. `--backend-url` for one run,
  `backend_url=` for one job. `MT_BACKEND`, `MT_MODEL`, `SUBTITLER_MT_SERVER`,
  `--mt-model` and `--mt-server` are gone.
- Nothing loads weights for a translated run: `translate.py` imports no torch and no
  transformers, which a test now checks by asking for a translation against a local
  stub and asserting neither module was imported.
- The STT weights are never freed to make room for a translator, because there is
  nothing to make room for. `pipeline` no longer calls `transcribe.release()`.
- The translator is no longer optional in compose: the `llama` service has no
  `profiles:` to switch it on. A run without a translator is a failure at the
  translation step, and `/api/health` says so with `translator_ready` and the address
  it tried.
- `mt serve` now defaults to 9931 as well, so the host command, the container and the
  default address all name the same port. (The host command is gone as of 2026-12-16: the
  compose file is the only thing that starts llama.cpp. The port it names is still 9931.)
- What survives the removal is the useful half: `--mt-context` and `--mt-glossary`
  shape the prompt; which model answers is llama.cpp's business — the GGUFs in the
  folder it mounts, loaded on the first request that names one and unloaded when the
  translation is over, because the machine has room for that model or the transcriber,
  not both.
