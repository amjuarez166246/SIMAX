"""
Desktop GUI Launcher for SIMAV_AXISIMETRICO.
Starts the local Streamlit server cleanly and opens the user's browser.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def _suppress_streamlit_onboarding() -> None:
    """Create ~/.streamlit/credentials.toml with blank email so first-time users never hit the email prompt."""
    cred_dir = Path.home() / ".streamlit"
    cred_file = cred_dir / "credentials.toml"
    if not cred_file.exists():
        try:
            cred_dir.mkdir(parents=True, exist_ok=True)
            cred_file.write_text('[general]\nemail = ""\n', encoding="utf-8")
        except Exception:
            pass


def launch_gui(port: int = 8501) -> int:
    _suppress_streamlit_onboarding()
    app_path = Path(__file__).resolve().parent / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
        "--browser.gatherUsageStats",
        "false",
    ]
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(launch_gui())
