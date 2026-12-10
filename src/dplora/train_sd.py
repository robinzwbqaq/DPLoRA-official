"""Stable Diffusion distillation and personalization with DPLoRA."""

from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
from transformers import CLIPTextModel, CLIPTokenizer

from .layers import inject
from .training import arguments, dataloader, json_records, setup, train, weight_dtype

UNET_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]
TEXT_TARGETS = ["q_proj", "k_proj", "v_proj", "out_proj"]


class CaptionImages(Dataset):
    def __init__(self, manifest, root, size, image_field, caption_field):
        self.root = Path(root) if root else Path(manifest).parent
        self.size = size
        self.examples = []
        for row in json_records(manifest):
            image, caption = row.get(image_field), row.get(caption_field)
            if not isinstance(image, str) or not image or not isinstance(caption, str):
                raise ValueError(f"Expected path and caption strings in {manifest}")
            self.examples.append((self.root / image, caption))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        path, caption = self.examples[index]
        with Image.open(path) as source:
            image = ImageOps.fit(
                ImageOps.exif_transpose(source).convert("RGB"),
                (self.size, self.size), method=Image.Resampling.BICUBIC,
            )
            pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 127.5 - 1
        return pixels, caption


class PriorImages(Dataset):
    """Pair instance examples with class examples for prior preservation."""

    def __init__(self, instances, prior):
        self.instances = instances
        self.prior = prior

    def __len__(self):
        return max(len(self.instances), len(self.prior))

    def __getitem__(self, index):
        return self.instances[index % len(self.instances)], self.prior[index % len(self.prior)]


def collate(rows):
    pixels, captions = zip(*rows)
    return torch.stack(pixels), list(captions)


class Denoiser(nn.Module):
    def __init__(self, unet, text_encoder, tokenizer):
        super().__init__()
        self.unet = unet
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer

    def encode(self, captions, device):
        tokens = self.tokenizer(
            captions, padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        ).input_ids.to(device)
        return self.text_encoder(tokens).last_hidden_state

    def forward(self, noisy, timesteps, captions, unconditional=None):
        hidden = self.encode(captions, noisy.device)
        conditional = self.unet(noisy, timesteps, hidden).sample
        if unconditional is None:
            return conditional
        return conditional, self.unet(noisy, timesteps, unconditional).sample


def randomized_conditioning(hidden):
    """Sample observed token vectors with replacement and preserve the input shape."""
    tokens = hidden.flatten(0, 1)
    indices = torch.randint(len(tokens), (len(tokens),), device=hidden.device)
    return tokens[indices].reshape_as(hidden)


def distillation_loss(student, teacher, noisy, timesteps, captions):
    with torch.no_grad():
        conditional = teacher.encode(captions, noisy.device)
        unconditional = randomized_conditioning(conditional)
        target_cond = teacher.unet(noisy, timesteps, conditional).sample
        target_uncond = teacher.unet(noisy, timesteps, unconditional).sample
    pred_cond, pred_uncond = student(noisy, timesteps, captions, unconditional)
    return F.mse_loss(pred_cond.float(), target_cond.float()) + F.mse_loss(
        pred_uncond.float(), target_uncond.float(),
    )


def load_denoiser(model_id, options):
    return Denoiser(
        UNet2DConditionModel.from_pretrained(model_id, subfolder="unet", **options),
        CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder", **options),
        CLIPTokenizer.from_pretrained(
            model_id, subfolder="tokenizer", local_files_only=options["local_files_only"]
        ),
    )


def main():
    parser = arguments(__doc__)
    parser.add_argument("--teacher-model", help="Fine-tuned teacher for distillation")
    parser.add_argument("--personalize", action="store_true", help="Train on instance image-caption pairs")
    parser.add_argument("--data", required=True, help="Local JSON or JSONL image-caption manifest")
    parser.add_argument("--image-root")
    parser.add_argument("--image-field", default="image")
    parser.add_argument("--caption-field", default="caption")
    parser.add_argument("--prior-data", help="Optional class image-caption manifest for personalization")
    parser.add_argument("--prior-weight", type=float, default=1.0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--text-learning-rate", type=float, default=1e-6)
    parser.add_argument("--unet-targets", nargs="+", default=UNET_TARGETS)
    parser.add_argument("--text-targets", nargs="+", default=TEXT_TARGETS)
    args = parser.parse_args()
    if bool(args.teacher_model) == args.personalize:
        parser.error("Choose --teacher-model for distillation or --personalize for instance training")
    if args.prior_data and not args.personalize:
        parser.error("--prior-data requires --personalize")
    if args.resolution < 8 or args.resolution % 8:
        parser.error("--resolution must be a positive multiple of 8")
    if not (0 < args.text_learning_rate < float("inf") and 0 <= args.prior_weight < float("inf")):
        parser.error("Expected positive text learning rate and nonnegative prior weight")
    accelerator = setup(parser, args)
    model_options = {
        "torch_dtype": weight_dtype(args.precision),
        "local_files_only": args.local_files_only,
    }
    scheduler_options = {"subfolder": "scheduler", "local_files_only": args.local_files_only}
    scheduler = DDPMScheduler.from_pretrained(args.base_model, **scheduler_options)
    vae = AutoencoderKL.from_pretrained(
        args.base_model, subfolder="vae", torch_dtype=torch.float32,
        local_files_only=args.local_files_only,
    )
    vae.requires_grad_(False).eval().to(accelerator.device)
    student = load_denoiser(args.base_model, model_options)
    teacher = None
    if args.teacher_model:
        teacher_scheduler = DDPMScheduler.from_pretrained(args.teacher_model, **scheduler_options)
        if (teacher_scheduler.config.prediction_type != scheduler.config.prediction_type
                or teacher_scheduler.alphas_cumprod.shape != scheduler.alphas_cumprod.shape
                or not torch.allclose(teacher_scheduler.alphas_cumprod, scheduler.alphas_cumprod)):
            parser.error("The base and teacher must use matching training noise schedules and prediction types")
        teacher = load_denoiser(args.teacher_model, model_options)
        teacher.requires_grad_(False).eval().to(accelerator.device)
        if (teacher.text_encoder.config.hidden_size != student.text_encoder.config.hidden_size
                or teacher.unet.config.in_channels != student.unet.config.in_channels):
            parser.error("The teacher and student must use compatible text and latent dimensions")

    inject(student.unet, args.unet_targets, args.rank, args.branches, args.scale, args.dropout)
    inject(student.text_encoder, args.text_targets, args.rank, args.branches, args.scale, args.dropout)
    if args.gradient_checkpointing:
        student.unet.enable_gradient_checkpointing()
        student.text_encoder.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    optimizer = torch.optim.AdamW([
        {"params": [p for p in student.unet.parameters() if p.requires_grad], "lr": args.learning_rate},
        {"params": [p for p in student.text_encoder.parameters() if p.requires_grad], "lr": args.text_learning_rate},
    ], weight_decay=args.weight_decay)

    dataset = CaptionImages(args.data, args.image_root, args.resolution, args.image_field, args.caption_field)
    batch_collate = collate
    if args.prior_data:
        dataset = PriorImages(dataset, CaptionImages(
            args.prior_data, args.image_root, args.resolution, args.image_field, args.caption_field,
        ))

        def batch_collate(rows):
            instances, prior = zip(*rows)
            return collate(instances), collate(prior)

    def loss_for_batch(model, batch):
        if args.prior_data:
            (images, captions), (class_images, class_captions) = batch
            instance_count = len(images)
            images = torch.cat([images, class_images])
            captions = captions + class_captions
        else:
            images, captions = batch
        with torch.no_grad():
            latents = vae.encode(images).latent_dist.sample() * vae.config.scaling_factor
            latents = latents.to(model_options["torch_dtype"])
            noise = torch.randn_like(latents)
            timesteps = torch.randint(scheduler.config.num_train_timesteps, (len(latents),), device=latents.device)
            noisy = scheduler.add_noise(latents, noise, timesteps)
        with accelerator.autocast():
            if teacher is not None:
                return distillation_loss(model, teacher, noisy, timesteps, captions)
            target = {
                "epsilon": lambda: noise,
                "v_prediction": lambda: scheduler.get_velocity(latents, noise, timesteps),
                "sample": lambda: latents,
            }[scheduler.config.prediction_type]()
            prediction = model(noisy, timesteps, captions)
            if args.prior_data:
                return F.mse_loss(prediction[:instance_count].float(), target[:instance_count].float()) + (
                    args.prior_weight * F.mse_loss(prediction[instance_count:].float(), target[instance_count:].float())
                )
            return F.mse_loss(prediction.float(), target.float())

    train(
        accelerator, args, student, dataloader(dataset, args, batch_collate), optimizer, loss_for_batch,
        lambda model: {"unet": model.unet, "text_encoder": model.text_encoder}, "sd",
    )


if __name__ == "__main__":
    main()
