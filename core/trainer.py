import argparse
import logging
from datetime import timedelta
from pathlib import Path
from typing import Dict, List

import diffusers
import numpy as np
import torch
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import InitProcessGroupKwargs, ProjectConfiguration, set_seed
from diffusers import (
    AutoencoderKLWan,
    FlowMatchEulerDiscreteScheduler,
    WanImageToVideoPipeline,
    WanTransformer3DModel,
)
from diffusers.optimization import get_scheduler
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel, UMT5EncoderModel

from core.dataset import ShowcaseDataset
from core.pipeline import build_condition, encode_references, encode_video
from core.utils import free_memory, list_checkpoints, prepare_checkpoint_dir


logger = get_logger(__name__, log_level="INFO")

WEIGHT_DTYPE = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class Trainer:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.weight_dtype = WEIGHT_DTYPE[args.mixed_precision]

        self.accelerator = Accelerator(
            project_config=ProjectConfiguration(project_dir=args.output_dir, logging_dir=Path(args.output_dir, "logs")),
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            mixed_precision=args.mixed_precision,
            log_with=None if args.report_to == "none" else args.report_to,
            kwargs_handlers=[InitProcessGroupKwargs(backend="nccl", timeout=timedelta(seconds=args.nccl_timeout))],
        )
        self.device = self.accelerator.device

        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO
        )
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()
        logger.info(self.accelerator.state, main_process_only=False)

        set_seed(args.seed)
        if self.accelerator.is_main_process:
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)

        self.load_models()

    def load_models(self) -> None:
        path = self.args.model_path
        self.tokenizer = AutoTokenizer.from_pretrained(path, subfolder="tokenizer")
        self.text_encoder = UMT5EncoderModel.from_pretrained(path, subfolder="text_encoder")
        self.image_processor = CLIPImageProcessor.from_pretrained(path, subfolder="image_processor")
        self.image_encoder = CLIPVisionModel.from_pretrained(path, subfolder="image_encoder")
        self.vae = AutoencoderKLWan.from_pretrained(path, subfolder="vae")
        self.transformer = WanTransformer3DModel.from_pretrained(path, subfolder="transformer")
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(path, subfolder="scheduler")
        for model in (self.text_encoder, self.image_encoder, self.vae, self.transformer):
            model.requires_grad_(False)
            model.eval()

    @torch.no_grad()
    def encode_text(self, prompt: str) -> torch.Tensor:
        ids = self.tokenizer(
            prompt, padding="max_length", max_length=512, truncation=True, add_special_tokens=True, return_tensors="pt"
        ).input_ids
        return self.text_encoder(ids.to(self.device))[0]

    @torch.no_grad()
    def encode_clip(self, image: np.ndarray) -> torch.Tensor:
        # do_rescale is left on as in the original training
        image = torch.from_numpy(image).permute(2, 0, 1)[None]
        inputs = self.image_processor(images=image, return_tensors="pt").to(self.device)
        return self.image_encoder(**inputs, output_hidden_states=True).hidden_states[-2]

    def prepare_dataset(self) -> None:
        args = self.args
        self.dataset = ShowcaseDataset(
            args.metadata,
            args.cache_dir,
            normal_frames=args.normal_frames,
            target_frames=args.target_frames,
            height=args.height,
            width=args.width,
            num_refs=args.num_refs,
            encoders={
                "text": self.encode_text,
                "clip": self.encode_clip,
                "video": lambda video: encode_video(self.vae, video, sample=True),
                "refs": lambda refs: encode_references(self.vae, refs, sample=True),
            },
        )

        logger.info("Encoding the dataset (samples in the cache are skipped)")
        self.vae.to(self.device, dtype=self.weight_dtype)
        self.text_encoder.to(self.device, dtype=self.weight_dtype)
        self.image_encoder.to(self.device)
        rank, world = self.accelerator.process_index, self.accelerator.num_processes
        for i in tqdm(range(rank, len(self.dataset), world), desc="Encoding", disable=rank != 0):
            self.dataset[i]
        self.accelerator.wait_for_everyone()
        for model in (self.vae, self.text_encoder, self.image_encoder):
            model.to("cpu")
        free_memory()

        self.data_loader = DataLoader(
            self.dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    def prepare_training(self) -> None:
        args = self.args
        self.transformer.add_adapter(
            LoraConfig(
                r=args.rank, lora_alpha=args.lora_alpha, init_lora_weights=True, target_modules=args.target_modules
            )
        )
        self.transformer.enable_gradient_checkpointing()

        params = [p for p in self.transformer.parameters() if p.requires_grad]
        logger.info(f"Trainable parameters: {sum(p.numel() for p in params):,}")
        self.optimizer = torch.optim.AdamW(
            params,
            lr=args.learning_rate,
            betas=(args.beta1, args.beta2),
            eps=args.epsilon,
            weight_decay=args.weight_decay,
        )
        # accelerate advances the scheduler num_processes times per step
        self.lr_scheduler = get_scheduler(
            "constant_with_warmup",
            optimizer=self.optimizer,
            num_warmup_steps=args.lr_warmup_steps * self.accelerator.num_processes,
        )

        self.accelerator.register_save_state_pre_hook(self._save_lora_hook)
        self.accelerator.register_load_state_pre_hook(self._load_lora_hook)
        self.transformer, self.optimizer, self.data_loader, self.lr_scheduler = self.accelerator.prepare(
            self.transformer, self.optimizer, self.data_loader, self.lr_scheduler
        )
        if args.report_to != "none":
            config = {k: v if isinstance(v, (int, float, str, bool)) else str(v) for k, v in vars(args).items()}
            self.accelerator.init_trackers("omnishowcase", config=config)

    def _save_lora_hook(self, models: List[torch.nn.Module], weights: List[Dict], output_dir: str) -> None:
        for model in models:
            lora = get_peft_model_state_dict(self.accelerator.unwrap_model(model))
            WanImageToVideoPipeline.save_lora_weights(output_dir, transformer_lora_layers=lora)
        weights.clear()

    def _load_lora_hook(self, models: List[torch.nn.Module], input_dir: str) -> None:
        state_dict = WanImageToVideoPipeline.lora_state_dict(input_dir, weight_name="pytorch_lora_weights.safetensors")
        state_dict = {k.removeprefix("transformer."): v for k, v in state_dict.items()}
        while models:
            result = set_peft_model_state_dict(self.accelerator.unwrap_model(models.pop()), state_dict)
            if result is not None and result.unexpected_keys:
                raise ValueError(f"Unexpected keys in the LoRA checkpoint: {result.unexpected_keys}")

    def save_checkpoint(self, step: int) -> None:
        if self.accelerator.is_main_process:
            path = prepare_checkpoint_dir(self.args.output_dir, step, self.args.checkpointing_limit)
            self.accelerator.save_state(str(path), safe_serialization=True)
            logger.info(f"Saved {path}")

    def resume(self) -> int:
        path = self.args.resume_from
        if path == "latest":
            checkpoints = list_checkpoints(self.args.output_dir)
            path = checkpoints[-1] if checkpoints else None
        if path is None:
            return 0
        self.accelerator.load_state(str(path))
        logger.info(f"Resumed from {path}")
        return int(Path(path).name.split("-")[1])

    def compute_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        batch = {k: v.to(self.device, dtype=torch.float32) for k, v in batch.items()}
        refs, normal, target = batch["ref_latents"], batch["normal_latents"], batch["target_latents"]
        b = target.shape[0]

        if self.args.ref_dropout > 0:
            drop = torch.rand(b, device=self.device) < self.args.ref_dropout
            refs = refs.masked_fill(drop.view(b, 1, 1, 1, 1), 0.0)

        condition, num_given = build_condition(refs, normal, target.shape[2])
        latents = torch.cat([refs, normal, target], dim=2)

        index = torch.randint(0, self.scheduler.config.num_train_timesteps, (b,))
        timesteps = self.scheduler.timesteps[index].to(self.device)
        sigmas = self.scheduler.sigmas[index].to(self.device, dtype=latents.dtype).view(b, 1, 1, 1, 1)
        noise = torch.randn_like(latents)
        noisy = (1.0 - sigmas) * latents + sigmas * noise
        noisy[:, :, :num_given] = latents[:, :, :num_given]

        pred = self.transformer(
            hidden_states=torch.cat([noisy, condition], dim=1),
            timestep=timesteps,
            encoder_hidden_states=batch["text_embeds"],
            encoder_hidden_states_image=batch["clip_embeds"],
            return_dict=False,
        )[0]
        velocity = noise - latents
        return torch.nn.functional.mse_loss(pred[:, :, num_given:].float(), velocity[:, :, num_given:].float())

    def train(self) -> None:
        args, accelerator = self.args, self.accelerator
        step = self.resume()
        logger.info(
            f"Training: {len(self.dataset)} samples, steps {step} -> {args.train_steps}, total batch size "
            f"{args.batch_size * accelerator.num_processes * args.gradient_accumulation_steps}"
        )
        progress = tqdm(
            total=args.train_steps, initial=step, desc="Training", disable=not accelerator.is_local_main_process
        )
        self.transformer.train()
        while step < args.train_steps:
            for batch in self.data_loader:
                logs = {}
                with accelerator.accumulate(self.transformer):
                    loss = self.compute_loss(batch)
                    accelerator.backward(loss)
                    if accelerator.sync_gradients:
                        grad_norm = accelerator.clip_grad_norm_(self.transformer.parameters(), args.max_grad_norm)
                        logs["grad_norm"] = grad_norm.item()
                    self.optimizer.step()
                    self.lr_scheduler.step()
                    self.optimizer.zero_grad()

                if not accelerator.sync_gradients:
                    continue
                step += 1
                logs.update(loss=loss.detach().item(), lr=self.lr_scheduler.get_last_lr()[0])
                progress.update(1)
                progress.set_postfix(logs)
                accelerator.log(logs, step=step)

                if step % args.checkpointing_steps == 0 or step == args.train_steps:
                    self.save_checkpoint(step)
                if step >= args.train_steps:
                    break

        accelerator.wait_for_everyone()
        accelerator.end_training()

    def fit(self) -> None:
        self.prepare_dataset()
        self.prepare_training()
        self.train()
