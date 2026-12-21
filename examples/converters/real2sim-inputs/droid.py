"""DROID episode -> ARS video-replay input directory (offline; no reconstruction or agent execution).

Run from a checkout: python examples/converters/real2sim-inputs/droid.py EPISODE_DIR --out NEW_DIR
"""
import argparse
import json
import os
from pathlib import Path

import av
import h5py
import numpy as np

from ars.agent_workflows_verified.driver.input_edit import write_manifest
from ars.agent_workflows_verified.scene_tools.lib import pose_xyz_euler, sha256_file


ROLES = ("wrist", "ext1", "ext2")


def camera_tracks(h5, metadata, frame_counts):
    """Pair decoded frames with capture rows; associate control by nearest timestamp."""
    control = h5["observation/timestamp/control/step_start"][:]
    tracks = {}
    for role in ROLES:
        serial = metadata[f"{role}_cam_serial"]
        count = frame_counts[serial]
        capture = h5[f"observation/timestamp/cameras/{serial}_estimated_capture"][:]
        if count not in (len(capture), len(capture) - 1):
            raise ValueError(f"{serial}: unsupported {count} frames / {len(capture)} timestamp rows")
        camera_times = capture[:count]
        nearest = np.abs(camera_times[:, None] - control).argmin(axis=1)
        tracks[serial] = dict(role=role, sample=list(range(count)),
            t_s=((camera_times - control[0]) / 1000).tolist(),
            capture_ms=camera_times.tolist(), control_sample=nearest.tolist(),
            control_offset_ms=(camera_times - control[nearest]).tolist(),
            dropped_samples=list(range(count, len(capture))),
            pairing="video frame i -> capture row i; unmatched trailing capture row omitted",
            pairing_verified=False)
    return tracks


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def convert(episode, out):
    """Write task, unchanged videos, capture tables, sampled cameras and robot recording."""
    episode, out = Path(episode).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    metadata_path, = episode.glob("metadata*.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    videos = {metadata[f"{role}_cam_serial"]: next(episode.rglob(
        Path(metadata[f"{role}_mp4_path"]).name)) for role in ROLES}
    counts = {}
    for serial, video in videos.items():
        with av.open(str(video)) as container:
            counts[serial] = sum(1 for _ in container.decode(video=0))
    h5_path = episode / "trajectory.h5"
    source = [h5_path, metadata_path, episode / "task.txt", *videos.values()]
    source_files = {p.relative_to(episode).as_posix(): sha256_file(p) for p in source}
    (out / "task.md").write_text("profile: video-replay\n"
        + (episode / "task.txt").read_text(encoding="utf-8").strip()
        + "\nRobots: 1 Franka Panda with Robotiq 2F-85 (DROID).\n", encoding="utf-8")
    (out / "videos").mkdir()
    (out / "timestamps").mkdir()
    cameras, recording_cameras, summaries = [], {}, {}
    with h5py.File(h5_path, "r") as h5:
        tracks = camera_tracks(h5, metadata, counts)
        control = h5["observation/timestamp/control/step_start"][:]
        for role_index, role in enumerate(ROLES):
            serial = metadata[f"{role}_cam_serial"]
            track = tracks[serial]
            times = np.asarray(track["t_s"])
            selected = set(np.abs(times[:, None] - np.linspace(times[0], times[-1], 9)).argmin(axis=0).tolist())
            frame_ids = [role_index * 100000 + i for i in sorted(selected)]
            video_out = out / "videos" / videos[serial].name
            os.link(videos[serial], video_out)
            directory = out / "frames" / role
            directory.mkdir(parents=True)
            extrinsics = h5[f"observation/camera_extrinsics/{serial}_left"][:]
            track["camera_to_world_opencv"] = [pose_xyz_euler(p).tolist() for p in extrinsics[:counts[serial]]]
            track["extrinsics_verified"] = role != "wrist"
            if role == "wrist":
                track["raw_gripper_offset_xyz_euler"] = h5[
                    f"observation/camera_extrinsics/{serial}_left_gripper_offset"][:counts[serial]].tolist()
                track["raw_camera_xyz_euler"] = extrinsics[:counts[serial]].tolist()
                track["extrinsics_status"] = "unverified; xyz cam-to-base interpretation, raw gripper-relative offset retained"
            with av.open(str(video_out)) as container:
                for i, frame in enumerate(container.decode(video=0)):
                    if i not in selected:
                        continue
                    fid = role_index * 100000 + i
                    image_path = directory / f"{fid}.png"
                    frame.to_image().save(image_path)
                    camera = dict(file=image_path.relative_to(out).as_posix(), frame_id=fid,
                        width=frame.width, height=frame.height,
                        intrinsic_matrix=h5[f"observation/camera_intrinsics/{serial}_left"][i].tolist(),
                        camera_to_world_opencv=track["camera_to_world_opencv"][i],
                        camera=serial, role=role, t_s=track["t_s"][i], sample=i,
                        video=f"videos/{videos[serial].name}", video_frame=i,
                        control_sample=track["control_sample"][i],
                        extrinsics_verified=track["extrinsics_verified"])
                    if role == "wrist":
                        camera.update(raw_gripper_offset_xyz_euler=track["raw_gripper_offset_xyz_euler"][i],
                            raw_camera_xyz_euler=track["raw_camera_xyz_euler"][i],
                            extrinsics_status=track["extrinsics_status"])
                    cameras.append(camera)
            _write(out / "timestamps" / f"{serial}.json", track)
            recording_cameras[serial] = dict(role=role, frames=frame_ids,
                t_s=[track["t_s"][i] for i in sorted(selected)],
                video=f"videos/{videos[serial].name}", timestamps=f"timestamps/{serial}.json")
            summaries[serial] = dict(role=role, frames=counts[serial], samples=len(control),
                duration_s=float(times[-1] - times[0]), first_offset_s=float(times[0]),
                last_offset_s=float(times[-1] - (control[-1] - control[0]) / 1000),
                nearest_control_max_abs_ms=max(abs(x) for x in track["control_offset_ms"]),
                dropped_samples=track["dropped_samples"], pairing_verified=False)
        observed = {name: data[:].tolist() for name, data in h5["observation/robot_state"].items()}
        recording = dict(schema="ars.droid-recording.v1", episode_uuid=metadata["uuid"],
            robot=dict(model="franka-panda", gripper="robotiq-2f85", serial=metadata["robot_serial"]),
            t0_ns=int(control[0]) * 1000000,
            control=dict(t_s=((control - control[0]) / 1000).tolist(),
                source="observation/timestamp/control/step_start", unit="milliseconds",
                action_hold="row k until control.t_s[k+1]; final row until recording end"),
            initial=dict(joint_positions=observed["joint_positions"][0],
                gripper_position=observed["gripper_position"][0]),
            actions={name: h5[f"action/{name}"][:].tolist() for name in ("joint_position", "gripper_position")},
            observed=observed, principal_camera=metadata["ext2_cam_serial"], cameras=recording_cameras,
            skip_action=h5["observation/timestamp/skip_action"][:].tolist(), source_files=source_files,
            alignment=summaries, world_frame="robot base; metres; Z-up",
            extrinsics_convention="scipy extrinsic xyz radians; camera-to-base",
            observation_t_s=((h5["observation/timestamp/robot_state/read_start"][:] - control[0]) / 1000).tolist())
        _write(out / "recording.json", recording)
    _write(out / "cameras.json", dict(frames=cameras))
    write_manifest(out)
    return dict(out=str(out), duration_s=recording["control"]["t_s"][-1], cameras=summaries)



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("episode", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new directory on the episode's file system (videos are hard links)")
    args = parser.parse_args(argv)
    print(json.dumps(convert(args.episode, args.out), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
