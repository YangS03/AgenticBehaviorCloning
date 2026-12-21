"""Build-revision coverage and entry depth for the scene reconstruction log."""
import re

HEADING = re.compile(r"^##\s+(.+?)\s*$")


def sections(text):
    """{heading: (driver lines, agent lines)} of the '## ' sections; '>' lines are driver/quoted lines."""
    found, current = {}, None
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            current = found.setdefault(match.group(1), ([], []))
        elif current is not None and line.strip():
            current[0 if line.lstrip().startswith(">") else 1].append(line.strip())
    return found


def agent_text(found, title, minimum):
    return sum(len(line) for line in found.get(title, ((), ()))[1]) >= minimum


def build_log(root, commit, minimum, git):
    path = root / "log.md"
    if not path.is_file():
        return {}, ["missing log.md at the scene root"], []
    found = sections(path.read_text(encoding="utf-8", errors="replace"))
    problems = [] if found.get("Understanding", ((), ()))[1] else ["no ## Understanding entry"]
    depth = [] if problems or agent_text(found, "Understanding", minimum) else ["short ## Understanding entry"]
    # The first scene is the driver seed. Records-only and evidence-only commits (log.md, evidence/final/, the
    # write_evidence sidecars evidence/*.json and the files they cite) document builds without creating another one.
    revisions = git(root, "log", "--first-parent", "--reverse", "--format=%h %s", commit, "--", ".",
                    ":(exclude)log.md", ":(exclude)evidence/final/**", ":(exclude,glob)evidence/*.json",
                    ":(exclude)evidence/files/**").splitlines()
    for n, revision in enumerate(revisions[1:], 1):
        title = f"Build {n}"
        if not found.get(title, ((), ()))[1]:
            problems.append(f"missing ## {title} entry ({revision})")
        elif not agent_text(found, title, minimum):
            depth.append(f"{title}: agent text shorter than {minimum} characters")
    return found, problems, depth


def build_feedback(root, commit, git):
    _, problems, _ = build_log(root, commit, 1, git)
    return {"verdict": "fail" if problems else "pass", "problems": problems}
