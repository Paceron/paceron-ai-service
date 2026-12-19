"""Carpetas de datos y de corridas, semillas y argumentos comunes de los scripts de pasos."""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

from .config import EXPERIMENT_DIR, Config, load_config
from .data import read_jsonl


def parser(description: str) -> argparse.ArgumentParser:
    for stream in (sys.stdout, sys.stderr):  # la consola de Windows no es UTF-8 por defecto
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=str(EXPERIMENT_DIR / "config.yaml"))
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="CLAVE=VALOR",
                    help="pisa una clave de la config (se puede repetir)")
    return ap


def config_from(args) -> Config:
    return load_config(args.config, args.overrides)


def data_dir(cfg: Config) -> Path:
    return cfg.resolve(cfg.output_dir) / "data"


def load_split(cfg: Config) -> tuple[list[dict], list[dict], list[dict]]:
    d = data_dir(cfg)
    missing = [n for n in ("train.jsonl", "eval.jsonl", "sandbox_cases.jsonl") if not (d / n).exists()]
    if missing:
        raise SystemExit(f"Faltan {missing} en {d}: corré primero step_01_prepare_data.py")
    return read_jsonl(d / "train.jsonl"), read_jsonl(d / "eval.jsonl"), read_jsonl(d / "sandbox_cases.jsonl")


def new_run_dir(cfg: Config) -> Path:
    name = cfg.run_name if cfg.run_name != "auto" else datetime.now().strftime("%Y%m%d-%H%M%S")
    path = cfg.resolve(cfg.output_dir) / "runs" / name
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"La corrida {path} ya existe: usá otro run_name")
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def latest_run(cfg: Config) -> Path:
    runs = sorted((cfg.resolve(cfg.output_dir) / "runs").glob("*/config.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit("No hay corridas todavía")
    return runs[-1].parent


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
