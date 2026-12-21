"""Local absolute paths in showcase text assets."""
import re

HOST_PATH = re.compile(r"""(?<![\w:/.-])(?:/(?:data|home|mnt|Users|Volumes)/|[A-Za-z]:[/\\])""")
