"""Portable evaluation receipts. A completed run is durable before starting the next."""
import json
import re

# --plumbing-only attempts no task, so its verdicts are its own: never success, failed or infra_failure.
SETUP_OK, SETUP_FAILED = "setup_ok", "setup_failed"


SECRETS = ((re.compile(r"(?i)\b(bearer|basic)\s+[^\s\"',;]+"), r"\1 <hidden>"),
           (re.compile(r"(?i)([\w-]*(?:key|token|secret|password|passwd|authorization|cookie)[\"']?\s*[:=]\s*)(?!(?:bearer|basic) <hidden>)[\"']?[^\s\"',;&]+"), r"\1<hidden>"),
           (re.compile(r"\b(?:sk|hf|ghp|gho|github_pat)[-_][\w-]{6,}[\w*.-]*"), "<hidden>"),
           (re.compile(r"://[^\s/@]+@"), "://<hidden>@"),
           (re.compile(r"(://[^\s?\"']+)\?[^\s\"']+"), r"\1?<hidden>"),
           (re.compile(r"(?<![\w:/.])(?:[A-Za-z]:)?[\\/](?:[^\s\\/\"':;,()]+[\\/])+"), ".../"))   # folders of this host
MESSAGE_CHARS = 300


def failure(kind, message):
    """One line for a receipt: `kind` and its message, without a traceback, secrets or the folders of this host."""
    text = str(message or "")
    head, trace, tail = text.partition("Traceback (most recent call last)")
    if trace:
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        text = head.strip() or (lines[-1] if len(lines) > 1 else "")
    text = " ".join(text.split())
    for pattern, shown in SECRETS:
        text = pattern.sub(shown, text)
    if len(text) > MESSAGE_CHARS:
        text = text[:MESSAGE_CHARS - 3] + "..."
    return f"{kind}: {text}" if text else kind


def write_json(path, data):
    pending = path.with_suffix(".new")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def cameras(row):
    use = row.get("camera_renderer")
    return "-" if not use else (use["renderer"] or "none") + ("" if use["captured"] else " (no image taken)")


def summarize(root, results, abort=None):
    write_json(root / "summary.json", dict(schema="ars.eval-summary.v1", runs=results, aborted=abort))
    lines = ["| Environment | Seed | Repeat | Verdict | First success step | Output tokens | Wall (s) | Agent cameras |",
             "|---|---:|---:|---|---:|---:|---:|---|"]
    setup = [row for row in results if row["verdict"] in (SETUP_OK, SETUP_FAILED)]
    if setup:
        passed = sum(row["verdict"] == SETUP_OK for row in setup)
        lines[:0] = [f"Setup check only (--plumbing-only): no task was attempted. {passed} of {len(setup)} environments passed.", ""]
    for row in results:
        step = (row["first_success"] or {}).get("step")
        tokens = (row["usage"] or {}).get("output")
        lines.append(f'| [{row["id"]}]({row["folder"]}/result.json) | {row["seed"]} | {row["repeat"]} | '
                     f'{row["verdict"]} | {step if step is not None else "-"} | '
                     f'{tokens if tokens is not None else "-"} | {row["wall_s"]:.2f} | {cameras(row)} |')
    for row in results:
        use = row.get("camera_renderer") or {}
        if use.get("note"):
            asked = {use["renderer"]: "", "auto": " (auto)"}.get(use["requested"], f' instead of {use["requested"]}')
            lines.extend(["", f'Agent cameras of {row["id"]} (seed {row["seed"]}, repeat {row["repeat"]}): '
                          f'{use["renderer"] or "no renderer"}{asked}: {use["note"]}'])
    for row in setup:
        if row["verdict"] == SETUP_FAILED:
            why = row.get("reason") or row.get("error") or "no result"
            lines.extend(["", f'Setup check of {row["id"]} (seed {row["seed"]}, repeat {row["repeat"]}) failed at '
                          f'{(row.get("plumbing") or {}).get("stage", "start")}: {why}'])
    for row in results:
        why = row.get("error") or row.get("video_error") or row.get("reason")
        if row["verdict"] == "infra_failure" and why:
            lines.extend(["", f'{row["id"]} (seed {row["seed"]}, repeat {row["repeat"]}) broke down: {why}'])
    for row in results:
        if row.get("renderer_note"):
            lines.extend(["", f'Final video of {row["id"]} (seed {row["seed"]}, repeat {row["repeat"]}): '
                          f'{row["renderer"]}: {row["renderer_note"]}'])
    for row in results:
        if row.get("thinking_time"):
            went = row["thinking_time"]
            lines.extend(["", f'Time went on while the agent of {row["id"]} (seed {row["seed"]}, repeat {row["repeat"]}) thought '
                          f'({went["mode"]}): {went["simulated_s"]:.1f} s simulated in {went["gaps"]} gaps between calls, '
                          f'{went["waiting_steps"]} waiting and {went["action_steps"]} action steps'])
    kept = [f'{row["id"]} (seed {row["seed"]}, repeat {row["repeat"]})' for row in results
            if (row.get("start_state") or {}).get("fallback")]
    if kept:
        lines.extend(["", "Every seeded start was rejected; the scene's own start was used: " + ", ".join(kept)])
    if abort:
        lines.extend(["", "Suite stopped: " + abort])
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
