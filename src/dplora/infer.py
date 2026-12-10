"""Run inference with the compact adapter from a training run."""

import argparse
import json
from pathlib import Path

import torch

from .checkpoint import load_adapters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Training output directory")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--base-model", help="Override the base model location recorded during training")
    parser.add_argument("--device", help="CUDA device, such as cuda:1. Defaults to cuda")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--image-output", type=Path, default=Path("output.png"))
    parser.add_argument("--inference-steps", type=int, default=30)
    parser.add_argument("--template", choices=["alpaca", "plain", "chat"])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.inference_steps, args.max_new_tokens) < 1:
        parser.error("Inference steps and maximum new tokens must be positive")

    adapter = args.run_dir / "adapter"
    config = json.loads((adapter / "training.json").read_text(encoding="utf-8"))
    base = args.base_model or config["base_model"]
    device = torch.device(args.device or "cuda")
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("Inference requires a CUDA-capable NVIDIA GPU")
    precision = args.precision or config["precision"]
    with torch.cuda.device(device):
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            parser.error("This GPU requires --precision fp16 or --precision fp32")
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    options = {"local_files_only": args.local_files_only}
    torch.manual_seed(args.seed)

    if config["task"] == "sd":
        from diffusers import StableDiffusionPipeline

        pipe = StableDiffusionPipeline.from_pretrained(base, torch_dtype=dtype, **options).to(device)
        load_adapters({"unet": pipe.unet, "text_encoder": pipe.text_encoder}, adapter)
        pipe.unet.eval()
        pipe.text_encoder.eval()
        with torch.inference_mode():
            image = pipe(args.prompt, num_inference_steps=args.inference_steps).images[0]
        args.image_output.parent.mkdir(parents=True, exist_ok=True)
        image.save(args.image_output)
        print(args.image_output)
    elif config["task"] == "llm":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .train_llm import ALPACA

        tokenizer = AutoTokenizer.from_pretrained(base, **options)
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, **options).to(device).eval()
        load_adapters({"model": model}, adapter)
        template = args.template or config["template"]
        if template == "chat":
            inputs = tokenizer.apply_chat_template(
                [{"role": "user", "content": args.prompt}], tokenize=True, add_generation_prompt=True,
                return_tensors="pt", return_dict=True,
            ).to(device)
        else:
            prompt = ALPACA.format(instruction=args.prompt) if template == "alpaca" else args.prompt
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            if tokenizer.bos_token_id is not None:
                tokens.insert(0, tokenizer.bos_token_id)
            if not tokens:
                parser.error("The prompt must produce at least one token")
            ids = torch.tensor([tokens], device=device)
            inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        with torch.inference_mode():
            result = model.generate(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                max_new_tokens=args.max_new_tokens, pad_token_id=pad_id,
            )
        prompt_length = inputs["input_ids"].shape[1]
        print(tokenizer.decode(result[0, prompt_length:], skip_special_tokens=True))
    else:
        parser.error(f"Unsupported training task: {config['task']}")


if __name__ == "__main__":
    main()
