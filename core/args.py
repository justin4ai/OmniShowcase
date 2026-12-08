import argparse


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OmniShowcase training", formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    g = p.add_argument_group("paths")
    g.add_argument("--model_path", required=True, help="Wan2.1-I2V-14B-480P-Diffusers folder")
    g.add_argument("--metadata", required=True, help="training metadata.jsonl")
    g.add_argument("--output_dir", required=True)
    g.add_argument("--cache_dir", default="./cache", help="cache of latents and embeddings")

    g = p.add_argument_group("data")
    g.add_argument("--normal_frames", type=int, default=25, help="frames of the normal turntable (4k + 1)")
    g.add_argument("--target_frames", type=int, default=80, help="frames of the target video (multiple of 4)")
    g.add_argument("--height", type=int, default=480)
    g.add_argument("--width", type=int, default=832)
    g.add_argument("--num_refs", type=int, default=4, help="reference views per sample, front view first")
    g.add_argument("--num_workers", type=int, default=8)

    g = p.add_argument_group("model")
    g.add_argument("--rank", type=int, default=128, help="LoRA rank")
    g.add_argument("--lora_alpha", type=int, default=128)
    g.add_argument("--target_modules", nargs="+", default=["to_q", "to_k", "to_v", "to_out.0"])
    g.add_argument("--ref_dropout", type=float, default=0.1,
                   help="probability of dropping the references of a sample (needed for three-way guidance)")

    g = p.add_argument_group("optimization")
    g.add_argument("--train_steps", type=int, default=33000)
    g.add_argument("--batch_size", type=int, default=1, help="batch size per GPU")
    g.add_argument("--gradient_accumulation_steps", type=int, default=1)
    g.add_argument("--learning_rate", type=float, default=2e-5)
    g.add_argument("--lr_warmup_steps", type=int, default=100)
    g.add_argument("--beta1", type=float, default=0.9)
    g.add_argument("--beta2", type=float, default=0.95)
    g.add_argument("--epsilon", type=float, default=1e-8)
    g.add_argument("--weight_decay", type=float, default=1e-4)
    g.add_argument("--max_grad_norm", type=float, default=1.0)
    g.add_argument("--mixed_precision", choices=["no", "fp16", "bf16"], default="bf16")
    g.add_argument("--seed", type=int, default=42)

    g = p.add_argument_group("checkpoints and logs")
    g.add_argument("--checkpointing_steps", type=int, default=1500)
    g.add_argument("--checkpointing_limit", type=int, default=None, help="keep only the latest N checkpoints")
    g.add_argument("--resume_from", default=None, help="checkpoint folder, or 'latest' for the last one in output_dir")
    g.add_argument("--report_to", choices=["tensorboard", "wandb", "none"], default="tensorboard")
    g.add_argument("--nccl_timeout", type=int, default=3600, help="timeout in seconds")

    args = p.parse_args()
    if args.normal_frames % 4 != 1 or args.target_frames % 4 != 0:
        p.error("--normal_frames must be 4k + 1 and --target_frames must be a multiple of 4")
    return args
