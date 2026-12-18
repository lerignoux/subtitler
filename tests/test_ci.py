"""The CI file is a claim about this repository, so the suite checks it the way it
checks the compose file: what would break, and what the workflow would notice."""
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CI = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
TRIGGERS = CI[True] if True in CI else CI["on"]  # yaml reads the bare `on:` key as True
WORKFLOWS = CI["jobs"]
LINT_STEPS = WORKFLOWS["web"]["steps"]
PY_STEPS = WORKFLOWS["python"]["steps"]


def run_of(steps) -> str:
    return "\n".join(s.get("run", "") for s in steps)


def test_the_linter_is_what_a_push_is_measured_by():
    """A linter nobody runs is a style file. `npm run lint` is the step, and it is the
    same command the README tells a contributor to run before committing."""
    runs = run_of(LINT_STEPS)
    assert "npm run lint" in runs, "the workflow runs the linter, not a copy of it"
    scripts = yaml.safe_load((ROOT / "package.json").read_text())["scripts"]
    assert scripts["lint"] == "eslint .", "one command, and the config is the repo's"
    assert "npm ci" in runs, "an install that respects the lockfile or nothing"


def test_the_browser_app_is_linted_and_its_tests_run():
    """The node tests import app/ modules directly, which is how a rename inside a
    helper started failing only in the browser. Lint and node --test travel together."""
    runs = run_of(LINT_STEPS)
    assert "npm run test:js" in runs, "the modules app.js imports are also executed"
    config = (ROOT / "eslint.config.js").read_text()
    assert "app/vendor" in config, "ffmpeg.wasm is downloaded, not ours to lint"
    assert "globals" in config and "browser" in config, "the app runs in a browser"


def test_the_python_is_linted_as_well_as_the_browser():
    """The web job's `npm run lint` has an equivalent here: ruff comes from the `[test]`
    extra, so one `pip install` gives CI the linter, and `tests/run.sh` runs the same four
    commands a contributor would."""
    runs = run_of(PY_STEPS)
    assert "ruff check" in runs, "the python half gets a linter too, before pytest"
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert any(d.startswith("ruff")
               for d in pyproject["project"]["optional-dependencies"]["test"]), \
        "the linter is installed by the same command CI uses"
    # the rule set is a claim about the code: the default errors, plus pyupgrade
    assert pyproject["tool"]["ruff"]["lint"]["select"] == ["E4", "E7", "E9", "F", "UP"]
    run_sh = (ROOT / "tests/run.sh").read_text()
    for lint in ("ruff", "eslint"):
        assert lint in run_sh, f"tests/run.sh is expected to run {lint}: local lint is CI lint"
    assert run_sh.count("subtitler tests tools") == run_of(PY_STEPS).count("subtitler tests tools"), \
        "the same files, the same order: a path list that drifts lints something else"


def test_the_python_suite_runs_without_the_stt_engine():
    """The suite imports fastapi, httpx and yaml — none of the 6 GB STT stack, because
    torch and transformers load inside load_cohere(). So CI is quick, and says so."""
    runs = run_of(PY_STEPS)
    assert "pytest" in runs and "pip install" in runs
    install = run_of(s for s in PY_STEPS if "dry-run" not in s.get("run", ""))
    assert "torch" not in install, \
        "the install must not pull the CUDA build of torch for a test that never loads it"
    # requirements.txt is still asked about, cheaply: a pin that stopped existing fails
    # here, in seconds, instead of an hour into a docker build
    assert "--dry-run" in runs and "requirements.txt" in runs


def test_the_runner_asks_for_the_toolchain_the_suite_needs():
    """The suite is not a mock: `extract_audio` asks ffmpeg where the silence is, and mux
    and burn are real calls. A runner without ffmpeg is 40-odd skipped tests, which is how
    PR #1's python job first came to fail: the modules were not marked, so they failed with
    FileNotFoundError instead of skipping. So the workflow installs the toolchain the image
    installs, and the modules that need it say so."""
    runs = run_of(PY_STEPS)
    assert "apt-get install" in runs and "ffmpeg" in runs, \
        "the media half of the suite really calls ffmpeg"
    assert "fonts-dejavu" in runs, "a burn draws letters from a font the runner has to have"
    for module in ("test_media", "test_pipeline", "test_config_and_burn",
                   "test_longaudio", "test_api"):
        text = (ROOT / "tests" / f"{module}.py").read_text()
        assert "needs_ffmpeg" in text, \
            f"{module} asks ffmpeg for something without saying what happens when it is gone"


def test_the_ci_covers_both_kinds_of_change():
    """A workflow that only runs on PRs leaves a broken main branch behind, and one
    that only runs the python suite never notices the browser app."""
    assert "push" in TRIGGERS and "pull_request" in TRIGGERS, "push, so main is checked too"
    assert set(WORKFLOWS) == {"web", "python"}, "one job per language, not more"


def test_the_checkout_does_not_depend_on_a_commit_github_throws_away():
    """PR #1 failed before a single test ran: `actions/checkout@v4` still asks for the
    Node 20 runtime the runners only force-run it on, and a run queued just before a push
    fetches the PR's merge commit after GitHub has replaced it, which is what `couldn't
    find remote ref` means. So the majors are recent, the superseded run is cancelled
    rather than left to fail on a ref that describes nothing, and the token is only good
    enough to read the repository with."""
    text = (ROOT / ".github/workflows/ci.yml").read_text()
    for old in ("checkout@v4", "setup-python@v4", "setup-node@v4"):
        assert old not in text, f"{old} is a deprecated runtime away from failing the job"
    assert "cancel-in-progress: true" in text, \
        "a run the branch already moved past should be cancelled, not failed"
    assert "contents: read" in text, "the suite reads the repository and writes nothing"
