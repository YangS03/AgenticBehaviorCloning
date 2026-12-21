"""Thread budget for standalone Blender processes."""
import os


def blender_threads():
    threads = os.environ.get("ARS_BLENDER_THREADS")
    return ["-t", threads] if threads else []
