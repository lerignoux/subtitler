"""Local video/audio -> subtitles (SRT/VTT/JSON or burned-in), transcribed locally."""

from importlib.metadata import PackageNotFoundError, version

# The number is written once, in pyproject.toml. Reading it from the installed
# metadata is what makes the start-up banner answer the question it exists for: not
# what the source says, but what this container was actually built with.
try:
    __version__ = version("subtitler")
except PackageNotFoundError:  # a checkout that was never installed
    __version__ = "0+unknown"
