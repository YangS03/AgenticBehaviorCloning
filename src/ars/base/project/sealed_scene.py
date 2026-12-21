"""What a sealed scene file (.arsscene) says about itself, read without unpacking it."""
import json

from ars.base.project.references import PATH as REFERENCES_PATH, SCHEMA as REFERENCES_SCHEMA
from ars.base.project.store import PackReader

REST_SCHEMA = "ars.scene-rest.v1"


def read_scene_rest(path):
    """The rest answer {verdict, reason, findings, horizon_s} a sealed scene records (base.process.stability.rest_answer);
    None in a file sealed before it was recorded."""
    with PackReader(path) as reader:
        for save in reader.saves():
            for rid in reader.manifest(save["id"])["records_added"]:
                record = reader.get_record(rid)
                if record["type"] == REST_SCHEMA:
                    return {key: record["body"][key] for key in ("verdict", "reason", "findings", "horizon_s")}
    return None


def read_scene_plan_id(path):
    with PackReader(path) as reader:
        if "identity/plan.json" not in reader.manifest(reader.head())["entries"]:
            return None
        return json.loads(b"".join(reader.read_file(reader.head(), "identity/plan.json")))["plan_id"]


def read_scene_manifest(path):
    with PackReader(path) as reader:
        return json.loads(b"".join(reader.read_file(reader.head(), "identity/manifest.json")))


def read_scene_references(path):
    """{scene file: reference} for the files a sealed scene names instead of carrying (base.project.references)."""
    with PackReader(path) as reader:
        if REFERENCES_PATH not in reader.manifest(reader.head())["entries"]:
            return {}
        raw = json.loads(b"".join(reader.read_file(reader.head(), REFERENCES_PATH)))
    if raw.get("schema") != REFERENCES_SCHEMA:
        raise ValueError(f"{path}: unsupported {REFERENCES_PATH} schema {raw.get('schema')!r}")
    return raw["files"]
