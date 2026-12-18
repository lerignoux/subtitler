from importlib.metadata import version

import pytest
from fastapi.testclient import TestClient

import subtitler.api as api
import subtitler.corrections as corr_mod
from subtitler.pipeline import Result
from tests.conftest import needs_ffmpeg

# The API refuses a job when the ffmpeg toolchain is unusable, which is what it is paid
# to do, so the suite describing a working API needs the toolchain to be there.
pytestmark = needs_ffmpeg


def fake_run(src, out_dir=None, **kwargs):
    """What the API thinks a job produced: one SRT, and one finished video when a
    video step was asked for."""
    out_dir.mkdir(parents=True, exist_ok=True)
    srt = out_dir / f"{src.stem}.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:02,000\nBonjour le monde\n", encoding="utf-8")
    video = None
    if kwargs.get("mux") or kwargs.get("burn_in"):
        video = out_dir / f"{src.stem}.subbed.mkv"
        video.write_bytes(b"mkv")
    return Result(
        source=src, out_dir=out_dir, language="fr", language_probability=0.9,
        subtitle_language="fr", duration=2.0,
        model=kwargs.get("model", "cohere-transcribe-2.0"),
        device="cpu", files={"srt": srt},
        muxed=video if kwargs.get("mux") else None,
        burned=video if kwargs.get("burn_in") else None, elapsed=1.25,
    )


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API with the STT pipeline replaced by a stub that only writes an SRT."""
    monkeypatch.setattr(api, "JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr(api, "JOBS", {})
    monkeypatch.setattr(api, "_ASKED", {})

    monkeypatch.setattr(api, "run", fake_run)
    with TestClient(api.app) as test_client:
        yield test_client


def test_mt_model_asks_the_translator_for_one_of_its_models(client, monkeypatch):
    """`mt_model=` is the control the translator's folder needs: two GGUFs live there,
    and which of them answers is a 5 GB or a 19.5 GB question."""
    asked = {}

    def capture(src, out_dir=None, **kwargs):
        asked.update(kwargs)
        return fake_run(src, out_dir, **kwargs)

    monkeypatch.setattr(api, "run", capture)
    monkeypatch.setattr(api.tr_mod, "model_names", lambda: ["Hy-MT3-7B-Q4_K_M"])
    upload(client, mt_model="Hy-MT3-7B-Q4_K_M")
    assert asked["translate_model"] == "Hy-MT3-7B-Q4_K_M"


def test_a_translator_model_that_is_not_there_says_so_before_the_job(client, monkeypatch):
    """An hour of transcription is not the place to find the name was wrong, and the
    translator only says so at the end of it. /api/health lists the names, and the post
    checks them."""
    monkeypatch.setattr(api.tr_mod, "model_names", lambda: ["Hy-MT3-7B-Q4_K_M"])
    res = upload(client, mt_model="Hy-MT3-30B-A3B-Q4_K_M")
    assert res.status_code == 400
    assert "Hy-MT3-7B-Q4_K_M" in res.json()["detail"]


def test_the_translator_names_are_the_api_s_answer(client, monkeypatch):
    """A caller choosing `mt_model=` has to be told what is on offer: the router's list,
    not the download names in gguf.py, and the page's picker needs the size with it."""
    monkeypatch.setattr(api.tr_mod, "model_details", lambda: [
        {"model": "Hy-MT3-7B-Q4_K_M", "loaded": False},
        {"model": "Hy-MT3-30B-A3B-Q4_K_M", "loaded": True}])
    body = client.get("/api/health").json()
    assert [(m["model"], m["loaded"]) for m in body["mt_models"]] == [
        ("Hy-MT3-7B-Q4_K_M", False), ("Hy-MT3-30B-A3B-Q4_K_M", True)]
    # the GGUF catalogue is what makes the choice a 5 GB or a 19.5 GB one
    assert body["mt_models"][0]["gb"] == 5.1
    assert body["mt_models"][1]["gb"] == 19.5
    assert body["mt_models"][1]["ram"] == "26GB"


def test_a_model_the_catalogue_does_not_know_still_shares_its_name(client, monkeypatch):
    """A GGUF someone dropped in /models is as askable as one this app downloaded: the
    router's word is enough, and the size is simply unknown."""
    monkeypatch.setattr(api.tr_mod, "model_details",
                        lambda: [{"model": "something-custom-Q6", "loaded": False}])
    body = client.get("/api/health").json()
    assert body["mt_models"] == [{"model": "something-custom-Q6", "loaded": False,
                                 "gb": None, "ram": None, "note": None}]


def test_a_running_job_can_be_asked_to_stop(client):
    """The page puts a Cancel next to the progress bar, and the ask has to reach the
    work rather than only pretty up the job entry: the flag the pipeline checks is the
    one the endpoint sets."""
    api.JOBS["run1"] = {"status": "running", "progress": 40.0, "message": "transcribing",
                        "source": "movie.mkv", "model": "cohere-transcribe-2.0",
                        "started": 0}
    body = client.post("/api/jobs/run1/cancel").json()
    assert body["status"] == "cancelling"
    assert api._ASKED["run1"](), "nothing was asked of the work"
    assert client.get("/api/jobs/run1").json()["status"] == "cancelling"


def test_a_job_that_is_over_answers_a_cancel_like_anything_else(client):
    """Too late is an answer, not an error: the page cannot tell a job it lost from one
    that finished a moment ago, and a 400 would look like the cancel failed."""
    api.JOBS["fin1"] = {"status": "done", "progress": 100.0, "message": "done",
                        "source": "movie.mkv", "started": 0}
    body = client.post("/api/jobs/fin1/cancel").json()
    assert body["status"] == "done"


def test_a_job_that_never_ran_has_nothing_to_stop(client):
    assert client.post("/api/jobs/never/cancel").status_code == 404


def test_the_rules_the_page_edited_reach_the_pipeline(client, monkeypatch):
    """The browser keeps its own copy of the rules and sends them with the job: the text
    it sends is the text that runs, not a hint the server may or may not read."""
    asked = {}

    def capture(src, out_dir=None, **kwargs):
        asked.update(kwargs)
        return fake_run(src, out_dir, **kwargs)

    monkeypatch.setattr(api, "run", capture)
    upload(client, corrections='[{"find": "LuoHeng", "replace": "Laurent"}]')
    assert [r.find for r in asked["corrections"]] == ["LuoHeng"]


def test_a_job_that_says_nothing_about_corrections_gets_the_shipped_ones(client, monkeypatch):
    """curl with no opinion about the transcript still gets the hesitations gone: the
    default is the file in the image, so an agent that never heard of corrections is not
    the one job that reads like the speaker."""
    asked = {}

    def capture(src, out_dir=None, **kwargs):
        asked.update(kwargs)
        return fake_run(src, out_dir, **kwargs)

    monkeypatch.setattr(api, "run", capture)
    upload(client)
    assert len(asked["corrections"]) == len(corr_mod.default_rules())


def test_a_correction_that_is_not_JSON_is_answered_before_the_job(client):
    """An hour of transcription is not the place to find a missing bracket."""
    res = upload(client, corrections="{not json")
    assert res.status_code == 400
    assert "not JSON" in res.json()["detail"]


def test_a_regex_that_does_not_compile_names_the_rule(client):
    res = upload(client, corrections='[{"find": "(", "replace": "x", "regex": true}]')
    assert res.status_code == 400
    assert "rule 1" in res.json()["detail"]


def test_the_page_asks_the_image_for_its_rules(client):
    """The editor starts somewhere: the page shows the file it ships, and the Download
    button has nothing to download that the server did not give it."""
    body = client.get("/api/corrections").json()
    assert body["rules"] >= 1
    assert '"find"' in body["text"]
    assert client.get("/api/health").json()["corrections"] == body["rules"]


def test_the_bar_is_the_job_and_not_the_transcription(client):
    """A transcription ends at 99% of its own phase, which is where the page sat while a
    2 h movie's translation generated for an hour. Each phase gets a slice, and the bar
    only moves up."""
    api.JOBS["mv"] = {"status": "running", "progress": 0.0, "message": "", "source": "m"}
    phases = api._phases(translating=True)
    cb = api._progress_cb("mv", phases)
    phase = api._phase_cb("mv")

    phase("extract")
    cb(30, 60)                                  # half of the extraction
    assert api.JOBS["mv"]["progress"] == 2.5
    phase("stt")
    cb(1800, 3600)                              # half an hour of a 2 h movie
    assert api.JOBS["mv"]["progress"] == 32.5
    phase("translate")
    cb(4000, 8000)                              # half the cues' worth of generation
    assert api.JOBS["mv"]["progress"] == 76.0
    assert api.JOBS["mv"]["message"] == "translating 4000 / 8000 characters of source"
    cb(1000, 8000)                              # a late report from a restarted phase
    assert api.JOBS["mv"]["progress"] == 76.0, "the bar went backwards"


def test_a_job_that_needs_no_translation_uses_the_whole_bar():
    """The translation's slice is not a hole to leave in the bar when there is no
    translation to fill it: the transcription is then worth up to 92%."""
    phases = api._phases(translating=False)
    assert "translate" not in phases
    assert phases["stt"] == (5.0, 92.0)


def test_a_cancelled_job_is_cancelled_and_not_an_error(client, monkeypatch):
    """The stop is the answer the page asked for: `cancelled` in the status, not the
    exception the pipeline raises to get there, and nothing half-written behind it."""
    from subtitler.cancel import Cancelled

    def stopped(src, out_dir=None, **kwargs):
        raise Cancelled("cancelled before part 3 of 8")

    monkeypatch.setattr(api, "run", stopped)
    job_id = upload(client).json()["job_id"]
    body = client.get(f"/api/jobs/{job_id}").json()
    assert body["status"] == "cancelled"
    assert "part 3 of 8" in body["message"]
    assert "download" not in body


def upload(client, name="movie.mkv", **data):
    form = {"model": "cohere-transcribe-2.0", "language": "fr", "formats": "srt,vtt"} | data
    return client.post("/api/transcribe",
                       files={"file": (name, b"fake-video-bytes", "video/x-matroska")},
                       data=form)


def test_health_reports_device_models_and_wasm(client):
    body = client.get("/api/health").json()
    assert body["ok"] is True
    # the answer to "is this container the code I am looking at": the banner prints the
    # same number, and curl is how an agent asks without a shell
    assert body["version"] == version("subtitler")
    assert body["source"].endswith("/subtitler")
    assert body["device"] in ("cpu", "cuda"), "a device, not a device/compute_type pair"
    assert "cohere-transcribe-2.0" in body["models"]
    # the picker has to say which engine loads what, and preselect the same thing
    # the CLI would with no --model
    assert any(m["engine"] == "cohere" for m in body["stt_models"])
    assert all(m["why"] for m in body["stt_models"])
    assert body["default_model"] in body["models"]
    assert "zh" in body["subtitle_languages"]
    assert isinstance(body["wasm"], bool)
    assert body["ffmpeg"] == {"ok": True, "error": ""}
    # a container without these keys is running the pre-chat-model image: /api/health
    # is how you tell a stale image from a translation that really did not improve
    assert body["backend_url"] == "http://llama:9931"
    assert isinstance(body["translator_ready"], bool)


def test_health_carries_what_subtitler_info_used_to_print(client):
    """The one report an agent can make without a shell in the container: which GGUFs are
    on disk, whether the STT engine's deps load, and where the weights live."""
    body = client.get("/api/health").json()
    stt = body["stt"]
    assert isinstance(stt["deps_ok"], bool) and stt["deps"]
    assert stt["weights"] and stt["chunk_mins"]
    assert stt["transformers"]
    assert isinstance(stt["warnings"], list)
    by_name = {m["name"]: m for m in body["translator_models"]}
    assert set(by_name) == {"7b", "30b", "30b-iq2"}
    assert by_name["30b"]["file"].endswith(".gguf")
    assert isinstance(by_name["30b"]["present"], bool)
    assert body["source"].endswith("/subtitler")


def test_health_names_a_served_translator_properly(client, monkeypatch):
    """Not just the URL: "did the translation improve?" is answered by which model
    answered it."""
    import subtitler.translate as tr

    monkeypatch.setattr(tr, "_BACKEND", "http://llama:8080")
    monkeypatch.setattr(tr, "_BACKEND_NAME", "Hy-MT3-30B-A3B-IQ2.gguf")
    body = client.get("/api/health").json()

    assert body["translator"] == "Hy-MT3-30B-A3B-IQ2.gguf"
    assert body["backend_url"] == "http://llama:8080"


def test_transcribe_refuses_when_ffmpeg_is_broken(client, monkeypatch):
    monkeypatch.setattr(api, "ffmpeg_ok", False)
    monkeypatch.setattr(api, "ffmpeg_error", "ffprobe: error while loading shared libraries: libquadmath.so.0")
    res = upload(client)
    assert res.status_code == 503
    assert "libquadmath" in res.json()["detail"]


def test_job_message_tracks_progress_and_stages(client):
    api.JOBS["abc123"] = {"status": "running", "progress": 0.0, "message": "queued",
                          "source": "movie.mkv", "started": 0}
    api._stage_cb("abc123")("translating fr -> zh with Qwen/Qwen3-4B-Instruct-2507")
    assert api.JOBS["abc123"]["message"] == (
        "translating fr -> zh with Qwen/Qwen3-4B-Instruct-2507")
    api._phase_cb("abc123")("stt")
    api._progress_cb("abc123", api._phases(translating=True))(30.0, 120.0)
    assert api.JOBS["abc123"]["progress"] == 18.8       # a quarter of the 5% .. 60% slice
    assert api.JOBS["abc123"]["message"] == "transcribing 30 / 120 s of audio"


def test_upload_over_the_limit_is_refused(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_UPLOAD_BYTES", 1024)
    res = client.post(
        "/api/transcribe",
        files={"file": ("huge.mkv", b"x" * 4096, "video/x-matroska")},
        data={"model": "cohere-transcribe-2.0", "formats": "srt"})
    assert res.status_code == 413
    assert "path=" in res.json()["detail"], "the answer names the way in that has no upload limit"
    assert not api.JOBS, "a refused upload must not leave a job behind"


def test_health_reports_the_upload_limit(client):
    assert client.get("/api/health").json()["max_upload"] == 1024 ** 3


def test_transcribe_returns_job_id_immediately(client):
    assert upload(client).json()["job_id"]


def test_job_completes_and_files_download(client):
    job_id = upload(client, formats="srt").json()["job_id"]
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done"
    assert job["progress"] == 100.0
    assert job["result"]["subtitle_language"] == "fr"
    assert "Bonjour le monde" in client.get(job["download"]["srt"]).text


def test_mux_and_burn_answer_with_the_video_they_produced(client):
    """`mux=1` / `burn=1` are how a client that only posted a `path=` gets a finished
    file back: it has no copy of the video to write the track into itself."""
    for field, kind in (("mux", "muxed"), ("burn", "burned")):
        job_id = upload(client, **{field: "1"}).json()["job_id"]
        job = client.get(f"/api/jobs/{job_id}").json()
        assert job["download"][kind].endswith(f"/file/{kind}"), f"{field}=1 has no download"
        assert client.get(job["download"][kind]).content == b"mkv"
        assert job["result"][kind], "the result names the file it wrote"


def test_out_dir_is_how_a_path_job_writes_beside_its_input(client, monkeypatch, tmp_path):
    """The queue task on the host needs the finished video back where the input is, not
    in a folder of the app's choosing — and `out_dir=` is checked like `path=` is."""
    where = tmp_path / "in"
    where.mkdir()
    monkeypatch.setattr(api, "INPUT_DIRS", [where])
    (where / "x.mkv").write_bytes(b"v")
    job_id = client.post("/api/transcribe",
                         data={"path": str(where / "x.mkv"), "formats": "srt", "mux": "1",
                               "out_dir": str(where)}).json()["job_id"]
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["result"]["muxed"].startswith(str(where)), "the output stayed in the jobs dir"


def test_out_dir_outside_the_roots_is_refused(client, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "INPUT_DIRS", [tmp_path])
    res = client.post("/api/transcribe",
                      data={"path": "/etc/hostname", "out_dir": "/tmp/elsewhere"})
    assert res.status_code == 400
    assert "out_dir" in res.json()["detail"] or "path" in res.json()["detail"]


def test_a_job_that_neither_muxes_nor_burns_offers_no_video(client):
    job_id = upload(client, formats="srt").json()["job_id"]
    job = client.get(f"/api/jobs/{job_id}").json()
    assert set(job["download"]) == {"srt"}
    assert job["result"]["muxed"] is None and job["result"]["burned"] is None


def test_upload_is_kept_in_the_job_directory(client):
    job_id = upload(client, name="movie.mkv").json()["job_id"]
    assert (api.JOBS_DIR / job_id / "movie.mkv").exists()


def test_only_requested_formats_are_offered(client):
    job = client.get(f"/api/jobs/{upload(client, formats='srt').json()['job_id']}").json()
    assert list(job["download"]) == ["srt"]


def test_failed_job_reports_the_error(client, monkeypatch):
    def boom(src, out_dir=None, **kwargs):
        raise ValueError("whisper exploded")

    monkeypatch.setattr(api, "run", boom)
    job = client.get(f"/api/jobs/{upload(client).json()['job_id']}").json()
    assert job["status"] == "error"
    assert "whisper exploded" in job["message"]
    assert client.get(f"/api/jobs/{job['job_id']}/file/srt").status_code == 404


def test_unknown_job_is_404(client):
    assert client.get("/api/jobs/doesnotexist").status_code == 404
    assert client.get("/api/jobs/doesnotexist/file/srt").status_code == 404


def test_unknown_format_is_404(client):
    job_id = upload(client, formats="srt").json()["job_id"]
    assert client.get(f"/api/jobs/{job_id}/file/vtt").status_code == 404


def test_font_endpoint_serves_the_font(client, tmp_path, monkeypatch):
    font = tmp_path / "DejaVuSans.ttf"
    font.write_bytes(b"fakefont")
    monkeypatch.setattr(api, "font_for",
                        lambda lang: {"family": "DejaVu Sans", "path": str(font), "size": 8})
    res = client.get("/api/font?lang=fr")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("font/")
    assert res.content == b"fakefont"


def test_font_endpoint_404_when_no_font_installed(client, monkeypatch):
    monkeypatch.setattr(api, "font_for", lambda lang: None)
    assert client.get("/api/font?lang=zh").status_code == 404


def test_web_ui_is_served(client):
    assert "subtitler" in client.get("/").text
    for path in ("/app.js", "/style.css", "/ffmpeg-ops.js", "/ffmpeg-client.js",
                 "/fonts.js"):
        assert client.get(path).status_code == 200


def test_the_page_states_what_it_is(client):
    """A self-hosted page says nothing about who wrote it or under what. The footer is
    the one place it does, and a rebuild that drops it leaves no other trace: the GitHub
    link is where an issue goes, the license badge is the only claim the repo makes."""
    page = client.get("/").text
    assert 'href="https://github.com/lerignoux/subtitler"' in page
    assert "Created with Qwen 3.8 flash next" in page
    assert 'title="GPL-3.0 license"' in page
    # the marks take the footer's colour through currentColor: pasting an icon back from
    # simpleicons.org brings its own fill (#181717), which is invisible on this page
    assert page.count('fill="currentColor"') >= 1
    assert "#181717" not in page


def test_the_page_is_the_job_and_nothing_else(client):
    """The page is the bar, the line under it, and the files a job wrote. A result area
    over them repeats what the status line already said, and a bar that only appears when
    a job starts is a page that looks like it has nowhere to put a job: the bar is there
    from the start, empty, and full when a generation finished."""
    page = client.get("/").text
    assert 'id="meta"' not in page, "the result data area is gone"
    assert "<h2>Result</h2>" not in page
    assert '<progress id="bar" max="100" value="0"></progress>' in page
    assert '<details id="preview_panel">' in page, "the preview starts closed"
    assert 'id="font-status"' in page, "a burn says how much of its font has arrived"
    assert 'class="primary"' in page, "the translator is the pick that matters on the page"


def test_the_burn_font_arrives_before_the_burn_needs_it():
    """Picking "burn into video" is the earliest the page knows it wants a font, and a
    CJK face is ~20 MB: the fetch starts there and keeps the bytes, so the burn after a
    two hour transcription does not spend two minutes downloading what it could have had
    during it."""
    from pathlib import Path

    app = Path(__file__).resolve().parents[1] / "app" / "app.js"
    js = app.read_text()
    assert "warmFont" in js, "the burn takes the font the page already downloaded"
    assert "'#video_output', '#sub_lang', '#language'" in js, "both picks start it"
    assert "browserBurns" in js, "a server-side burn wants no font in the browser"

    fonts = (app.parent / "fonts.js").read_text()
    assert "asked.has(lang)" in fonts and "ready.set(lang" in fonts, \
        "one download per language, and the bytes outlive the download"


def test_the_model_picker_names_the_engine_of_each_model():
    """The picker never keeps its own copy of which model is which: the list comes from
    the API, and each option says what loads it and why to pick it."""
    from pathlib import Path

    js = (Path(__file__).resolve().parents[1] / "app" / "app.js").read_text()
    assert "stt_models" in js, "the picker reads the list the API builds, not a copy"
    assert "Cohere Transcribe 2" in js, "the group label names the engine that loads them"
    assert "optgroup" in js and ".title" in js, "the why shows in the picker"


def test_a_job_pushes_its_state_instead_of_being_asked_for(client):
    """A 20 s job used to cost a request every 800 ms per open page. One websocket
    carries the same updates, in the same body the GET returns."""
    api.JOBS["w1"] = {"status": "running", "progress": 10.0, "message": "loading stt",
                      "source": "x.mov", "result": None}
    with client.websocket_connect("/ws/jobs/w1") as ws:
        first = ws.receive_json()
        assert first["status"] == "running" and first["progress"] == 10.0
        assert first["job_id"] == "w1", "the client needs to know which job this is"

        api.JOBS["w1"].update(
            status="done", progress=100.0, message="done",
            result={"files": {"srt": "x", "vtt": "x", "json": "x"},
                    "duration": 12.0, "elapsed": 9.0, "language": "fr",
                    "subtitle_language": "en", "model": "cohere-transcribe-2.0", "device": "cpu",
                    "language_probability": 0.99},
        )
        second = ws.receive_json()
        assert second["status"] == "done"
        assert set(second["download"]) == {"srt", "vtt", "json"}, "the GET's shape"


def test_an_unknown_job_over_the_socket_answers_instead_of_hanging(client):
    """The page reloads into a job id the server forgot (the container restarted): the
    socket has to say so, or the browser waits on a connection that sends nothing."""
    with client.websocket_connect("/ws/jobs/never-heard") as ws:
        msg = ws.receive_json()
        assert msg["status"] == "error" and "unknown" in msg["message"]


def test_an_old_bookmark_naming_a_whisper_model_is_refused(client):
    """`-m large-v3` survives in shell history and saved bookmarks. The endpoint answers
    with the names it actually has, before writing a job nothing can run."""
    r = client.post("/api/transcribe",
                    files={"file": ("old.mkv", b"x", "video/x-matroska")},
                    data={"model": "large-v3", "language": "fr", "formats": "srt"})
    assert r.status_code == 400
    assert "removed" in r.text
    assert "cohere-transcribe-2.0" in r.text, "names what to post instead"


def _wait(client, job_id):
    """curl has no websocket: the job is polled over plain GET until it ends."""
    for _ in range(50):
        body = client.get(f"/api/jobs/{job_id}").json()
        if body["status"] in ("done", "error"):
            return body
    raise AssertionError("job never finished")


def test_a_file_already_on_the_server_is_posted_as_a_path(client, tmp_path):
    """No upload for the 40 GB recording: it is already where the container sees it."""
    movie = tmp_path / "jobs" / "big.mkv"
    movie.parent.mkdir(parents=True, exist_ok=True)
    movie.write_bytes(b"x")

    job_id = client.post("/api/transcribe",
                         data={"path": str(movie), "formats": "srt"}).json()["job_id"]
    body = _wait(client, job_id)

    assert body["status"] == "done"
    assert body["source"] == "big.mkv"
    assert body["download"]["srt"].startswith("/api/jobs/")


def test_a_path_relative_to_the_jobs_dir_is_enough(client, tmp_path):
    movie = tmp_path / "jobs" / "relative.mkv"
    movie.parent.mkdir(parents=True, exist_ok=True)
    movie.write_bytes(b"x")

    job_id = client.post("/api/transcribe", data={"path": "relative.mkv"}).json()["job_id"]
    assert _wait(client, job_id)["source"] == "relative.mkv"


def test_a_path_outside_the_allowed_roots_is_refused(client):
    for bad in ("/etc/passwd", "../private.mkv", "/app/jobs/../../etc/shadow"):
        assert client.post("/api/transcribe", data={"path": bad}).status_code == 400


def test_an_input_dir_can_be_allowed(client, tmp_path, monkeypatch):
    from subtitler.config import INPUT_DIRS

    outside = tmp_path / "downloads"
    outside.mkdir()
    (outside / "from_nas.mkv").write_bytes(b"x")
    monkeypatch.setattr(api, "INPUT_DIRS", [outside])

    job_id = client.post("/api/transcribe",
                         data={"path": str(outside / "from_nas.mkv")}).json()["job_id"]
    assert _wait(client, job_id)["source"] == "from_nas.mkv"
    assert INPUT_DIRS == []            # the config default, until a mount says otherwise


def test_a_missing_path_is_a_four_oh_four_not_a_failed_job(client):
    res = client.post("/api/transcribe", data={"path": "nope.mkv"})
    assert res.status_code == 404
    assert "no such file" in res.json()["detail"]


def test_exactly_one_of_file_and_path(client):
    assert client.post("/api/transcribe", data={}).status_code == 400
    res = client.post("/api/transcribe", data={"path": "x.mkv"},
                      files={"file": ("x.mkv", b"x", "video/x-matroska")})
    assert res.status_code == 400


def test_the_mt_flags_travel_from_the_form_to_the_pipeline(client, tmp_path, monkeypatch):
    """--mt-server/--mt-glossary over the wire, for a client that cannot run a CLI."""
    seen = {}

    def capture(src, out_dir=None, **kwargs):
        seen.update(kwargs)
        return Result(source=src, out_dir=out_dir, language="fr", language_probability=.9,
                      subtitle_language="fr", duration=2.0, model="m", device="cpu",
                      files={}, elapsed=1.0)

    monkeypatch.setattr(api, "run", capture)
    terms = tmp_path / "jobs" / "terms.tsv"
    terms.parent.mkdir(parents=True, exist_ok=True)
    terms.write_text("英伟达\tNvidia\n", encoding="utf-8")

    job_id = client.post("/api/transcribe",
                         data={"path": str(terms), "backend_url": "http://127.0.0.1:9931",
                               "mt_context": "4",
                               "mt_glossary": "terms.tsv"}).json()["job_id"]
    _wait(client, job_id)

    assert seen["backend_url"] == "http://127.0.0.1:9931"
    assert seen["translate_context"] == 4
    assert str(seen["translate_glossary"]).endswith("terms.tsv")


def test_the_job_list_is_what_a_cut_connection_falls_back_on(client, tmp_path):
    movie = tmp_path / "jobs" / "lost.mkv"
    movie.parent.mkdir(parents=True, exist_ok=True)
    movie.write_bytes(b"x")
    job_id = client.post("/api/transcribe", data={"path": str(movie)}).json()["job_id"]
    _wait(client, job_id)

    listed = client.get("/api/jobs").json()
    assert [j["job_id"] for j in listed] == [job_id]
    assert listed[0]["status"] == "done"
    assert listed[0]["source"] == "lost.mkv"
