"""MLflow: the logger of a training, and the server of the UI."""

import signal
import socket
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Any

from hanzigen.files import read_json
from hanzigen.paths import MLFLOW_ARTIFACTS, MLFLOW_DIR, MLFLOW_URI, StagePaths
from hanzigen.records import save_record
from hanzigen.terminal import say

if TYPE_CHECKING:
    from lightning.pytorch.loggers import MLFlowLogger


def start_logging(
    name: str, record: dict[str, Any], stage: StagePaths, resume: bool
) -> MLFlowLogger:
    """The logger of a stage, in the experiment `name`.

    Saves the record of the training that starts. One that continues keeps its run.
    """
    from lightning.pytorch.loggers import MLFlowLogger
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    MLFLOW_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    run_id = read_json(stage.started).get("mlflow_run_id") if resume else None
    if run_id is not None:
        try:
            MlflowClient(MLFLOW_URI).get_run(run_id)
        except MlflowException:  # the tracking folder was deleted
            run_id = None
    logger = MLFlowLogger(
        experiment_name=name,
        run_name=stage.folder.name,
        run_id=run_id,
        tracking_uri=MLFLOW_URI,
        artifact_location=MLFLOW_ARTIFACTS.resolve().as_uri(),
    )
    # A run that continues has them already, and MLflow refuses to change one.
    if run_id is None:
        logger.log_hyperparams(record)
    save_record(record | {"mlflow_run_id": logger.run_id}, stage.started)
    return logger


def serve(port: int) -> None:
    """Serve the MLflow UI until Ctrl+C."""
    if _answers(port):
        raise RuntimeError(f"port {port} is in use: choose another with --port")
    MLFLOW_DIR.mkdir(exist_ok=True)
    log = MLFLOW_DIR / "server.log"
    say("mlflow", "starting ...")
    command = [sys.executable, "-m", "mlflow", "server", "--port", str(port)]
    with log.open("w", encoding="utf-8") as output:
        server = subprocess.Popen(
            [*command, "--backend-store-uri", MLFLOW_URI],
            stdout=output,
            stderr=output,
        )
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        while server.poll() is None and not _answers(port):
            time.sleep(0.2)
        if server.poll() is None:
            say("mlflow", f"http://127.0.0.1:{port}  (Ctrl+C stops it)")
        server.wait()
        raise RuntimeError(f"the MLflow server stopped: see {log}")
    except KeyboardInterrupt:
        say("mlflow", "stopped")
    finally:
        signal.signal(signal.SIGTERM, previous)
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


def _answers(port: int) -> bool:
    """Whether something listens on `port` of this machine."""
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0
