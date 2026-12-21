"""Locate the ffmpeg executable for video tools."""
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import sys


def resolve_ffmpeg():
    for candidate in (os.environ.get("ARS_FFMPEG"), "ffmpeg"):
        if candidate and (exe := shutil.which(candidate)):
            return exe

    bindir = Path(sys.prefix) / ("Library/bin" if os.name == "nt" else "bin")
    if exe := shutil.which("ffmpeg", path=str(bindir)):
        return exe

    package = find_spec("imageio_ffmpeg")
    if package:
        binaries = Path(package.origin).parent / "binaries"
        for candidate in binaries.glob("ffmpeg-*"):
            if exe := shutil.which(str(candidate)):
                return exe
    raise FileNotFoundError("ffmpeg was not found. Set ARS_FFMPEG to the path of an ffmpeg executable.")
