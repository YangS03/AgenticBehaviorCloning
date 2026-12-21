"""Associate explicit image evidence, numerical readings and optional state frames."""
import hashlib
from io import BytesIO
import json
from pathlib import Path


def run(photo_path, render_path, segmentation_path, names_path, key_texts, context, *, frame_path=None):
    inputs = {}
    key_texts = list(key_texts)
    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate JSON field: {key}")
            value[key] = item
        return value
    def read(name, path):
        path = Path(path).resolve()
        raw = path.read_bytes()
        inputs[name] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
        return raw
    try:
        import numpy as np
        from PIL import Image
        from ars.agent_workflows_verified.scene_tools.compare import compare_arrays, parse_key, overlay
        def rgb(name, path):
            with Image.open(BytesIO(read(name, path))) as image:
                inputs[name].update(width=image.width,height=image.height)
                return np.asarray(image.convert("RGB"), dtype=np.uint8)
        photo, rendered = rgb("photo", photo_path), rgb("render", render_path)
        with np.load(BytesIO(read("segmentation", segmentation_path)), allow_pickle=False) as archive:
            if archive.files != ["seg"]:
                raise ValueError("segmentation archive must contain only seg")
            segmentation = archive["seg"]
        given = json.loads(read("names", names_path), object_pairs_hook=unique_object)
        if not isinstance(given, dict) or any(not isinstance(value, str) or not value for value in given.values()):
            raise ValueError("names must map integer labels to nonempty names")
        names = {int(key): value for key, value in given.items()}
        if len(names) != len(given) or len(set(names.values())) != len(names):
            raise ValueError("duplicate segmentation labels or names")
        associated = None
        if frame_path is not None:
            raw = read("state_frame", frame_path)
            # Validate the exact bytes whose digest is recorded, without copying the input file.
            from ars.base.records.frames import validate_frame
            frame = validate_frame(json.loads(raw, object_pairs_hook=unique_object))
            associated = {"identity": frame["identity"], "sequence": frame["sequence"],
                          "request_id": frame["request_id"], "generation": frame["state"]["generation"],
                          "step": frame["state"]["step"], "world_id": frame["state"]["world_id"], "config_sha256": frame["state"]["config_sha256"]}
        result = compare_arrays(photo, rendered, segmentation, names, [parse_key(text) for text in key_texts])
        images = {"beside.png": np.concatenate([rendered, result["fitted"]], axis=1),
                  "overlay.png": overlay(result["fitted"], result["pairs"])}
        outputs = {}
        for name, pixels in images.items():
            target = context.path / name
            with target.open("xb") as stream:
                Image.fromarray(pixels).save(stream, format="PNG")
            outputs[name] = {"file": name, "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
        measured = sum(item["photo"] is not None for item in result["objects"].values())
        result["lines"] = [line.replace("look sheet still shows", "beside image still shows") for line in result["lines"]]
        missing = [name for name, item in result["objects"].items() if item["photo"] is None or item["sim"] is None]
        value = {**context.identity(), "schema": "ars.real2sim-comparison.v1", "status": "COMPLETE",
                 "measurement": ("PARTIAL" if missing else "MEASURED") if measured else "UNMEASURED",
                 "measured_objects": measured, "requested_objects": len(key_texts), "missing_objects": missing,
                 "observation_origin": "external_images_not_attested_by_worker", "state_frame": associated,
                 "observation_receipt": None,
                 "inputs": inputs, "keys": list(key_texts), "outputs": outputs,
                 **{key: result[key] for key in ("objects", "score", "stretch", "lines")}}
        context.write("comparison.json", value)
        context.write("manifest.json", {**context.identity(), "status": "COMPLETE", "comparison": "comparison.json"})
        return value
    except Exception as exc:
        context.write("failure.json", {**context.identity(), "status": "INCOMPLETE", "inputs": inputs,
                                       "error": f"{type(exc).__name__}: {exc}"})
        raise
