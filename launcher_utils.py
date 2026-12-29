"""Utility functions for managing app registries, safe launching, and synthetic logs."""

from __future__ import annotations

import csv
import json
import os
import platform
import random
import shlex
import subprocess
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


def load_apps(apps_path: Path) -> list[dict[str, Any]]:
    """Load application definitions from JSON."""
    if not apps_path.exists():
        return []
    with open(apps_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_apps(apps_path: Path, apps: list[dict[str, Any]]) -> None:
    """Persist application definitions to JSON."""
    apps_path.parent.mkdir(parents=True, exist_ok=True)
    with open(apps_path, "w", encoding="utf-8") as f:
        json.dump(apps, f, indent=2)


def load_history(history_path: Path) -> pd.DataFrame:
    """Load launch history CSV into a pandas DataFrame."""
    expected_cols = [
        "timestamp",
        "app_name",
        "category",
        "hour",
        "day_of_week",
        "workspace_mode",
        "duration_min",
    ]
    if not history_path.exists():
        return pd.DataFrame(columns=expected_cols)
    df = pd.read_csv(history_path)
    for col in expected_cols:
        if col not in df.columns:
            df[col] = None
    return df


def append_launch_log(
    history_path: Path,
    app_name: str,
    category: str,
    workspace_mode: str,
    duration_min: int = 30,
) -> None:
    """Append a single launch event to the CSV history log."""
    now = datetime.now()
    row = [
        now.strftime("%Y-%m-%d %H:%M:%S"),
        app_name,
        category,
        now.hour,
        now.weekday(),
        workspace_mode,
        duration_min,
    ]
    file_exists = history_path.exists()
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp",
                "app_name",
                "category",
                "hour",
                "day_of_week",
                "workspace_mode",
                "duration_min",
            ])
        writer.writerow(row)


def launch_target(
    app: dict[str, Any],
    dry_run: bool = True,
) -> tuple[bool, str]:
    """Launch an app's URL or local command safely (supports dry-run mode)."""
    name = app.get("name", "App")
    url = (app.get("url") or "").strip()
    command = (app.get("command") or "").strip()

    if dry_run:
        target = command or url or "no target configured"
        return True, f"[Dry-Run] Simulated launch for {name} -> {target}"

    if url:
        try:
            webbrowser.open(url)
            return True, f"Opened URL for {name}: {url}"
        except Exception as exc:
            return False, f"Failed to open URL: {exc}"

    if command:
        try:
            # Use shlex.split without shell=True for safer subprocess execution
            args = shlex.split(command, posix=(platform.system() != "Windows"))
            subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True, f"Started process for {name}: {command}"
        except FileNotFoundError:
            return False, f"Executable not found on PATH: {command}"
        except Exception as exc:
            return False, f"Failed to launch command: {exc}"

    return False, f"No command or URL configured for {name}."


def generate_synthetic_history(
    apps: list[dict[str, Any]],
    history_path: Path,
    n_rows: int = 60,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic synthetic launch logs for demoing ML recommendations."""
    rng = random.Random(seed)
    modes = ["Coding", "ML Research", "DevOps", "Writing"]
    mode_to_apps = {
        "Coding": ["VS Code", "Terminal", "GitHub", "Postman"],
        "ML Research": ["JupyterLab", "Kaggle", "Terminal"],
        "DevOps": ["Docker Desktop", "Terminal", "GitHub"],
        "Writing": ["Obsidian"],
    }
    app_cat_map = {a["name"]: a.get("category", "Utilities") for a in apps}
    available_names = [a["name"] for a in apps] or ["Terminal"]

    base = datetime.now() - timedelta(days=14)
    rows = []
    for i in range(n_rows):
        mode = rng.choice(modes)
        candidates = [n for n in mode_to_apps.get(mode, available_names) if n in app_cat_map]
        app_name = rng.choice(candidates or available_names)
        hour = {
            "Coding": rng.choice([9, 10, 11, 13, 14]),
            "ML Research": rng.choice([14, 15, 16, 17]),
            "DevOps": rng.choice([10, 11, 16]),
            "Writing": rng.choice([18, 19, 20, 21]),
        }[mode]
        ts = base + timedelta(hours=i * 5, minutes=rng.randint(0, 50))
        rows.append({
            "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "app_name": app_name,
            "category": app_cat_map.get(app_name, "Utilities"),
            "hour": hour,
            "day_of_week": ts.weekday(),
            "workspace_mode": mode,
            "duration_min": rng.choice([20, 30, 45, 60, 90, 120]),
        })

    df = pd.DataFrame(rows)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(history_path, index=False)
    return df
