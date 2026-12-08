from typing import List, Optional, Tuple

import numpy as np
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.pipelines.wan.pipeline_output import WanPipelineOutput
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image

from core.utils import load_reference


VAE_TEMPORAL_FACTOR = 4


def _latent_stats(vae: AutoencoderKLWan, ref: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    mean = torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1).to(ref.device, ref.dtype)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(ref.device, ref.dtype)
    return mean, inv_std


@torch.no_grad()
def encode_video(vae: AutoencoderKLWan, video: torch.Tensor, sample: bool = False) -> torch.Tensor:
    dist = vae.encode(video.to(vae.device, dtype=vae.dtype)).latent_dist
    latents = dist.sample() if sample else dist.mode()
    mean, inv_std = _latent_stats(vae, latents)
    return (latents - mean) * inv_std


@torch.no_grad()
def encode_references(vae: AutoencoderKLWan, refs: List[np.ndarray], sample: bool = False) -> torch.Tensor:
    latents = []
    for ref in refs:
        image = torch.from_numpy(ref).permute(2, 0, 1) * 2.0 - 1.0
        latents.append(encode_video(vae, image[None, :, None], sample=sample))
    return torch.cat(latents, dim=2)


def build_condition(
    ref_latents: torch.Tensor, normal_latents: torch.Tensor, num_target_latents: int
) -> Tuple[torch.Tensor, int]:
    # [mask (4) | clean latents (16)], ordered as references, normals, target
    given = torch.cat([ref_latents, normal_latents], dim=2)
    b, c, num_given, h, w = given.shape
    condition = given.new_zeros(b, VAE_TEMPORAL_FACTOR + c, num_given + num_target_latents, h, w)
    condition[:, :VAE_TEMPORAL_FACTOR, :num_given] = 1.0
    condition[:, VAE_TEMPORAL_FACTOR:, :num_given] = given
    return condition, num_given


class OmniShowcasePipeline(WanImageToVideoPipeline):
    @torch.no_grad()
    def encode_clip_image(self, image: np.ndarray) -> torch.Tensor:
        device = self._execution_device
        image = torch.from_numpy(image).permute(2, 0, 1)[None].to(device)
        inputs = self.image_processor(images=image, return_tensors="pt", do_rescale=False).to(device)
        return self.image_encoder(**inputs, output_hidden_states=True).hidden_states[-2]

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        normal_video: np.ndarray,
        ref_images: List[str],
        height: int = 480,
        width: int = 832,
        num_target_frames: int = 80,
        num_inference_steps: int = 50,
        guidance_scale_text: float = 5.0,
        guidance_scale_ref: float = 5.0,
        generator: Optional[torch.Generator] = None,
    ) -> WanPipelineOutput:
        num_normal_frames = len(normal_video)
        if num_normal_frames % VAE_TEMPORAL_FACTOR != 1 or num_target_frames % VAE_TEMPORAL_FACTOR != 0:
            raise ValueError("normal_video must have 4k + 1 frames and num_target_frames must be a multiple of 4")

        device = self._execution_device
        dtype = self.transformer.dtype

        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt=prompt, do_classifier_free_guidance=True, max_sequence_length=512, device=device
        )
        prompt_embeds = prompt_embeds.to(dtype)
        negative_prompt_embeds = negative_prompt_embeds.to(dtype)
        refs = [load_reference(p, height, width) for p in ref_images]
        image_embeds = self.encode_clip_image(refs[0]).to(dtype)

        ref_latents = encode_references(self.vae, refs).float()
        normal = self.video_processor.preprocess(
            [Image.fromarray(f) for f in normal_video], height=height, width=width
        ).to(device, dtype=torch.float32)
        normal_latents = encode_video(self.vae, normal.permute(1, 0, 2, 3)[None]).float()
        condition, num_given = build_condition(ref_latents, normal_latents, num_target_frames // VAE_TEMPORAL_FACTOR)
        given = condition[:, VAE_TEMPORAL_FACTOR:, :num_given]

        num_refs = len(refs)
        condition_no_ref = condition.clone()
        condition_no_ref[:, VAE_TEMPORAL_FACTOR:, :num_refs] = 0.0

        shape = (1, self.vae.config.z_dim, *condition.shape[2:])
        latents = randn_tensor(shape, generator=generator, device=device, dtype=torch.float32)
        latents[:, :, :num_given] = given

        def denoise(latents, condition, text_embeds, t):
            return self.transformer(
                hidden_states=torch.cat([latents, condition], dim=1).to(dtype),
                timestep=t.expand(latents.shape[0]),
                encoder_hidden_states=text_embeds,
                encoder_hidden_states_image=image_embeds,
                return_dict=False,
            )[0]

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        for t in self.progress_bar(self.scheduler.timesteps):
            latents_no_ref = latents.clone()
            latents_no_ref[:, :, :num_refs] = 0.0

            pred_ref = denoise(latents, condition, negative_prompt_embeds, t)
            pred_uncond = denoise(latents_no_ref, condition_no_ref, negative_prompt_embeds, t)
            pred_full = denoise(latents, condition, prompt_embeds, t)
            noise_pred = (
                pred_uncond
                + guidance_scale_ref * (pred_ref - pred_uncond)
                + guidance_scale_text * (pred_full - pred_ref)
            )

            noise_pred[:, :, :num_given] = 0.0
            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0].float()
            latents[:, :, :num_given] = given

        latents = latents[:, :, num_refs:]
        mean, inv_std = _latent_stats(self.vae, latents)
        video = self.vae.decode(latents / inv_std + mean, return_dict=False)[0]
        video = self.video_processor.postprocess_video(video, output_type="np")
        self.maybe_free_model_hooks()
        return WanPipelineOutput(frames=video[:, num_normal_frames:])
