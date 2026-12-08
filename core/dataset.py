import hashlib
import os
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset

from core.utils import load_metadata, load_reference, load_video


def _key(*parts: Any) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def _to_video_tensor(frames: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float() / 255.0 * 2.0 - 1.0


class ShowcaseDataset(Dataset):
    def __init__(
        self,
        metadata_path: str,
        cache_dir: str,
        normal_frames: int,
        target_frames: int,
        height: int,
        width: int,
        num_refs: int,
        encoders: Dict[str, Callable],
    ) -> None:
        self.samples = load_metadata(metadata_path)
        self.cache_dir = Path(cache_dir)
        self.normal_frames = normal_frames
        self.target_frames = target_frames
        self.height = height
        self.width = width
        self.num_refs = num_refs
        self.encoders = encoders

        missing: List[Path] = []
        for s in self.samples:
            if "target" not in s:
                raise ValueError(f"Sample {s['id']} has no target video")
            if len(s["refs"]) < num_refs:
                raise ValueError(f"Sample {s['id']} has {len(s['refs'])} reference images, {num_refs} are required")
            s["refs"] = s["refs"][:num_refs]
            missing += [p for p in [s["normal"], s["target"], *s["refs"]] if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} files are missing, e.g. {missing[0]}")

    def __len__(self) -> int:
        return len(self.samples)

    def _cached(self, kind: str, key: str, encode: Callable[[], Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        path = self.cache_dir / kind / f"{key}.safetensors"
        if path.exists():
            return load_file(path)
        tensors = {k: v.detach().cpu().contiguous() for k, v in encode().items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        save_file(tensors, tmp)
        os.replace(tmp, path)
        return tensors

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        s = self.samples[index]
        h, w = self.height, self.width

        def encode_video():
            normal = load_video(s["normal"], self.normal_frames, h, w)
            target = load_video(s["target"], self.target_frames, h, w)
            return {
                "normal": self.encoders["video"](_to_video_tensor(normal))[0],
                "target": self.encoders["video"](_to_video_tensor(target))[0],
            }

        def encode_refs():
            return {"refs": self.encoders["refs"]([load_reference(p, h, w) for p in s["refs"]])[0]}

        size = f"{h}x{w}"
        video = self._cached(
            "video_latents",
            _key(s["normal"], s["target"], self.normal_frames, self.target_frames, size),
            encode_video,
        )
        refs = self._cached("ref_latents", _key(*s["refs"], size), encode_refs)
        text = self._cached(
            "text_embeds", _key(s["prompt"]), lambda: {"text": self.encoders["text"](s["prompt"])[0]}
        )
        clip = self._cached(
            "clip_embeds",
            _key(s["refs"][0], size),
            lambda: {"clip": self.encoders["clip"](load_reference(s["refs"][0], h, w))[0]},
        )
        return {
            "ref_latents": refs["refs"],
            "normal_latents": video["normal"],
            "target_latents": video["target"],
            "text_embeds": text["text"],
            "clip_embeds": clip["clip"],
        }
