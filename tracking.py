import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def _normalize_value(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, dict):
        return {k: _normalize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_value(v) for v in value]
    return value


def _json_dump(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_normalize_value(payload), indent=2, sort_keys=True), encoding="utf-8")


def _json_load(path, default):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def get_git_commit(cwd):
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "unknown"


class ExperimentTracker:
    def __init__(
        self,
        *,
        config,
        out_dir,
        master_process,
        use_wandb=False,
        wandb_project="xsa",
        wandb_run_name="xsa",
        use_swanlab=False,
        swanlab_project="xsa",
        swanlab_workspace="",
        run_group="",
        run_name="",
        cwd=".",
        resume=False,
    ):
        self.master_process = master_process
        self.out_dir = Path(out_dir)
        self.artifact_dir = self.out_dir / "artifacts"
        self.history = []
        self.diagnostics = []
        self.backend_names = []
        self._wandb = None
        self._swanlab = None
        self.resume = resume
        self.metadata_path = self.artifact_dir / "run_metadata.json"
        self.curves_path = self.artifact_dir / "train_curves.json"
        self.diag_path = self.artifact_dir / "diag_bias_by_layer.json"
        self.previous_metadata = _json_load(self.metadata_path, {}) if resume else {}
        if resume:
            self.history = _json_load(self.curves_path, {}).get("history", [])
            self.diagnostics = _json_load(self.diag_path, {}).get("history", [])
        self.run_info = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": get_git_commit(cwd),
            "config": _normalize_value(config),
            "run_group": run_group,
            "run_name": run_name or wandb_run_name,
            "resume": resume,
        }
        if self.previous_metadata:
            self.run_info["previous_run_info"] = self.previous_metadata
        if not master_process:
            return
        if use_wandb:
            try:
                import wandb
            except ImportError as exc:
                raise RuntimeError("wandb_log=True but wandb is not installed. Install it or disable wandb_log.") from exc

            wandb_init_kwargs = {
                "project": wandb_project,
                "name": wandb_run_name,
                "config": config,
                "group": run_group or None,
            }
            previous_wandb_run_id = self.previous_metadata.get("wandb_run_id")
            if resume and previous_wandb_run_id:
                wandb_init_kwargs["id"] = previous_wandb_run_id
                wandb_init_kwargs["resume"] = "allow"
            wandb.init(
                **wandb_init_kwargs,
            )
            self._wandb = wandb
            self.run_info["wandb_run_id"] = getattr(wandb.run, "id", None)
            self.backend_names.append("wandb")
        if use_swanlab:
            try:
                import swanlab
            except ImportError as exc:
                raise RuntimeError(
                    "use_swanlab=True but swanlab is not installed. Install it or disable use_swanlab."
                ) from exc

            init_kwargs = {
                "project": swanlab_project,
                "experiment_name": run_name or wandb_run_name,
                "config": config,
            }
            if swanlab_workspace:
                init_kwargs["workspace"] = swanlab_workspace
            if run_group:
                init_kwargs["tags"] = [run_group]
            previous_swanlab_run_id = self.previous_metadata.get("swanlab_run_id")
            if resume and previous_swanlab_run_id:
                init_kwargs["id"] = previous_swanlab_run_id
                init_kwargs["resume"] = True
            swanlab_run = swanlab.init(**init_kwargs)
            self._swanlab = swanlab
            self.run_info["swanlab_run_id"] = getattr(swanlab_run, "id", None)
            self.backend_names.append("swanlab")
        _json_dump(self.metadata_path, self.run_info)

    def log_scalars(self, metrics, step=None):
        if not self.master_process:
            return
        payload = _normalize_value(metrics)
        if step is not None:
            payload.setdefault("iter", step)
        if self._wandb is not None:
            self._wandb.log(payload, step=step)
        if self._swanlab is not None:
            self._swanlab.log(payload)

    def add_train_curve_point(self, point):
        if not self.master_process:
            return
        self.history.append(_normalize_value(point))
        _json_dump(
            self.curves_path,
            {
                "run_info": self.run_info,
                "history": self.history,
            },
        )

    def add_diagnostics(self, payload):
        if not self.master_process:
            return
        self.diagnostics.append(_normalize_value(payload))
        _json_dump(
            self.diag_path,
            {
                "run_info": self.run_info,
                "history": self.diagnostics,
            },
        )

    def write_json(self, relative_path, payload):
        if not self.master_process:
            return
        _json_dump(self.out_dir / relative_path, payload)

    def finish(self):
        if not self.master_process:
            return
        if self._wandb is not None:
            self._wandb.finish()
        if self._swanlab is not None and hasattr(self._swanlab, "finish"):
            self._swanlab.finish()
