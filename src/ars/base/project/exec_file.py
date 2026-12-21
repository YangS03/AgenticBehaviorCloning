"""Assemble closed episode runs into a content-addressed execution pack."""
import json
from pathlib import Path
import shutil

from ars.base.project.store import PackReader, ProjectStore, pack, unpack
from ars.base.project.bundle import canonical, sha, _work, _write_files
from ars.base.project.sealed_scene import read_scene_manifest, read_scene_plan_id


def pack_exec(scene, out, *, run_dirs):
    """Pack one closed run directory per episode, preserving the F1 Outcome verbatim."""
    scene_file_id = sha(canonical(read_scene_manifest(scene)))
    plan_id = read_scene_plan_id(scene)
    with _work() as work:
        store = ProjectStore.create(work / "store", "exec")
        sources, episodes = {}, []
        for index, directory in enumerate(run_dirs):
            directory = Path(directory)
            outcomes = sorted(directory.glob("episode-*-outcome.json"))
            rollout_path = directory / 'rollout.json'
            rollout = json.loads(rollout_path.read_bytes()) if rollout_path.is_file() else None
            if rollout is None and len(outcomes) != 1:
                raise ValueError(f"expected one Outcome in episode run directory: {directory}")
            outcome = rollout['attempts'][-1]['outcome'] if rollout else json.loads(outcomes[0].read_bytes())
            episode_id = outcome["episode_id"]
            prefix = f"episode-{index:06d}"
            payload = work / prefix
            payload.mkdir()
            if rollout is not None:
                for path in directory.glob('episode-*'):
                    if path.is_file():shutil.copyfile(path, payload/path.name)
                for name in ('rollout.json', 'segments.jsonl', 'trace.jsonl'):
                    path = directory/name
                    if path.is_file():shutil.copyfile(path, payload/name)
                if (directory/'trajectories').is_dir():
                    shutil.copytree(directory/'trajectories', payload/'trajectories')
            absent = []
            for name in (outcomes[0].name, f"episode-{episode_id}-task.json", "run.json", "launch-record.json",
                         "leak_flags.json"):
                path = directory / name
                if path.is_file():
                    shutil.copyfile(path, payload / name)
                else:
                    absent.append(name)
            agent = directory / "agent"
            interventions, flags = [], []
            if agent.is_dir():
                sources[prefix + "-agent"] = agent
                for path in sorted(agent.glob("session-*/persistence")):
                    persistence = ProjectStore(path)
                    for line in (path / "records.jsonl").read_bytes().splitlines():
                        record = persistence.get_record(json.loads(line)["id"])
                        if record["type"] == "ars.intervention.v1":
                            interventions.append(record["body"])
                        elif record["type"] in {"ars.leak-flag.v1", "ars.leak_flag.v1", "leak_flag"}:
                            flags.append(record["body"])
            else:
                absent.append("agent")
            if (payload / "leak_flags.json").is_file():
                flags.extend(json.loads((payload / "leak_flags.json").read_bytes()))
            journals = []
            for path in sorted(directory.rglob("operations.sqlite")):
                relative = path.relative_to(directory)
                # ProjectStore rejects open SQLite sidecars before packing.
                for member in sorted(path.parent.glob("operations.sqlite*")):
                    target = payload / member.relative_to(directory)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(member, target)
                journals.append(prefix + "/" + relative.as_posix())
            if not journals:
                absent.append("operations.sqlite")
            task_name = f"episode-{episode_id}-task.json"
            task = payload / task_name
            source_run = payload / "run.json"
            run = dict(schema="ars.exec-run.v1", episode_id=rollout['episode_id'] if rollout else episode_id, scene_file_id=scene_file_id,
                       plan_id=plan_id, task_sha=sha(task.read_bytes()) if task.is_file() else None,
                       source=json.loads(source_run.read_bytes()) if source_run.is_file() else None)
            episode = dict(run=run, outcome=outcome, interventions=interventions, leak_flags=flags,
                           budgets_used=outcome["usage"],
                           task=prefix + "/" + task_name if task.is_file() else None,
                           session_logs=prefix + "-agent" if agent.is_dir() else None,
                           journals=journals, absent=absent)
            if rollout is not None:
                episode.update(episode_id=rollout['episode_id'], attempts=rollout['attempts'],
                               trajectories=[dict(row, file=prefix+'/'+row['file']) for row in rollout['trajectories']],
                               segments=[dict(row, file=prefix+'/'+row['file']) for row in rollout['trajectories']
                                         if row['header']['segment']['kind'] == 'full'],
                               budgets_used=rollout['budgets_used'])
                for attempt in rollout['attempts']:
                    store.put_record(attempt['outcome']['schema'], attempt['outcome'])
                for row in rollout['trajectories']:
                    store.put_record('ars.trajectory.v1', row['header'])
            store.put_record(run["schema"], run)
            store.put_record(outcome["schema"], outcome)
            for body in interventions:
                store.put_record("ars.intervention.v1", body)
            for body in flags:
                store.put_record("ars.leak-flag.v1", body)
            sources[prefix] = payload
            episodes.append(episode)
        if not episodes:
            raise ValueError("at least one episode run directory is required")
        snapshot = store.save(sources, label="episodes")
        files = {name: entry["sha256"] for name, entry in store.manifest(snapshot)["entries"].items()}
        manifest = dict(schema="ars.exec-file.v1", scene_file_id=scene_file_id, plan_id=plan_id,
                        episodes=episodes, files=files)
        exec_id = sha(canonical(manifest))
        _write_files(work / "identity", {"manifest.json": canonical(manifest)})
        sources["identity"] = work / "identity"
        store.save(sources, label="execution")
        out = Path(out).resolve()
        if out.exists():
            if read_exec_manifest(out) != manifest:
                raise FileExistsError(out)
        else:
            pack(store.path, out)
        return dict(exec_id=exec_id, execution=str(out), scene_file_id=scene_file_id, plan_id=plan_id)


def read_exec_manifest(path):
    with PackReader(path) as reader:
        return json.loads(b"".join(reader.read_file(reader.head(), "identity/manifest.json")))


def unpack_exec(path, dest):
    """Restore the project store; materialize its head to read episode files."""
    return unpack(path, dest)
