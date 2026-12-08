import gc
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image


def load_metadata(path: str) -> List[Dict[str, Any]]:
    path = Path(path).absolute()
    root = path.parent
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            sample = {
                "id": str(item["id"]),
                "prompt": item["prompt"],
                "normal": root / item["normal"],
                "refs": [root / p for p in item["refs"]],
            }
            if item.get("target"):
                sample["target"] = root / item["target"]
            samples.append(sample)
    return samples


def load_video(path: str, num_frames: int, height: int, width: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while len(frames) < num_frames:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(cv2.resize(frame, (width, height)))
    cap.release()
    if not frames:
        raise ValueError(f"Could not read video: {path}")
    frames += [frames[-1]] * (num_frames - len(frames))
    return np.stack(frames)


def load_reference(path: str, height: int, width: int) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    scale = min(width / img.width, height / img.height)
    w, h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    canvas.paste(img.resize((w, h), Image.BICUBIC), ((width - w) // 2, (height - h) // 2))
    return np.asarray(canvas).astype(np.float32) / 255.0


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def list_checkpoints(output_dir: str) -> List[Path]:
    return sorted(Path(output_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))


def prepare_checkpoint_dir(output_dir: str, step: int, limit: Optional[int]) -> Path:
    save_path = Path(output_dir) / f"checkpoint-{step}"
    if limit is not None:
        existing = [p for p in list_checkpoints(output_dir) if p != save_path]
        for old in existing[: max(0, len(existing) - limit + 1)]:
            shutil.rmtree(old, ignore_errors=True)
    return save_path
