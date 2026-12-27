"""Fill in the missing Chinese characters of a font."""

import os

# Set before MLflow is imported: no notices, and no hints for agents.
os.environ.setdefault("MLFLOW_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
