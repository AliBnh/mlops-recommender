"""Appliquer Feast et synchroniser les profils, y compris les événements de 2000."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import subprocess

repo = Path(__file__).resolve().parent
now = datetime.now(timezone.utc) + timedelta(seconds=1)
end = now.strftime("%Y-%m-%dT%H:%M:%S")
for args in [
    ["apply"],
    ["materialize", "1999-01-01T00:00:00", end],
    ["materialize-incremental", (now + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%S")],
]:
    print("feast", *args, flush=True)
    subprocess.run(["feast", *args], cwd=repo / "feature_repo", check=True)
