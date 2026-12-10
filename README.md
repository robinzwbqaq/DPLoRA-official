# DPLoRA

Official implementation of **DPLoRA: Stable Diffusion Model distillation via Dynamic Parallel LoRA branches**. Train domain adapters for Stable Diffusion, personalize a diffusion model with instance images, or fine-tune a causal language model. The repository contains the DPLoRA implementation, training and inference entry points.

## GPU environment

Use Linux, Python 3.10 or later, and a CUDA-capable NVIDIA GPU. The commands below create a Python 3.11 environment with PyTorch 2.6 and CUDA 12.4. Use a [PyTorch CUDA build](https://pytorch.org/get-started/previous-versions/) compatible with your NVIDIA driver if your host uses a different CUDA setup.

```bash
nvidia-smi
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[sd,llm,data]'
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

Run the commands from the repository root. `--precision bf16` is the training default. GPUs without BF16 support can use `--precision fp16` or `--precision fp32`. Set `CUDA_VISIBLE_DEVICES` to select GPUs. The commands accept a local model directory or a Hugging Face Hub model ID. Authenticate with `hf auth login` for gated models. For offline runs, set `HF_HUB_OFFLINE=1`, provide model directories and local dataset sources, and add `--local-files-only` to training and inference.

## Stable Diffusion distillation

Use an SD 1.x Diffusers checkpoint as the base and a compatible fine-tuned checkpoint as the teacher. Both need `unet/`, `text_encoder/`, `tokenizer/`, and `scheduler/` directories. The base also needs `vae/` and, for inference, `model_index.json` and all components it references. Base and teacher must share the training noise schedule, prediction type, and latent and text dimensions. Export a single-file checkpoint to Diffusers layout before training.

### Training data

The paper trains on [LAION-220k](https://huggingface.co/datasets/laion/220k-GPT4Vision-captions-from-LIVIS). The preparation command downloads the official `lvis_caption_url.parquet`, resolves each image URL, and writes `data/laion/train.jsonl` plus the local images. It uses the `short_caption` field from the reference training script. Published image URLs can change over time, and the command reports skipped records.

```bash
dplora-prepare-data laion --output-dir data/laion
```

If you have the reference project's `train_dataset.parquet` with embedded image bytes, pass it directly to preparation to preserve the training split. Use `--image-root` with an extracted COCO image directory when the local Parquet file only has URLs.

```bash
dplora-prepare-data laion --source /path/to/train_dataset.parquet --output-dir data/laion
```

For a custom collection, provide a JSONL manifest with `image` and `caption` fields. Relative image paths resolve against the manifest directory.

### Training

```bash
dplora-train-sd \
  --base-model models/sd15 \
  --teacher-model models/realistic-vision \
  --data data/laion/train.jsonl \
  --output-dir outputs/realistic \
  --rank 32 --branches 8 --resolution 512 \
  --learning-rate 1e-5 --text-learning-rate 1e-6 \
  --precision bf16 --batch-size 2 --grad-accum 8 --steps 70000 \
  --gradient-checkpointing --save-every 5000
```

The paper uses LAION-220k image-caption pairs, 70,000 optimizer updates, and a global batch size of 16. The command above sets that global batch on one GPU. For the eight-GPU setup, prefix the command with `accelerate launch --multi_gpu --num_processes 8 -m`, replace `dplora-train-sd` with `dplora.train_sd`, and use `--batch-size 2 --grad-accum 1`. Global batch size is the number of processes times the per-process batch size times the accumulation count. Train one adapter per teacher using the same base model. The paper uses Realistic Vision V4.0, YesMix V3.5, and DisneyPixar. Its image benchmark uses [MS-COCO 30k](https://huggingface.co/datasets/sayakpaul/coco-30-val-2014) captions from the COCO 2014 validation set.

### Stable Diffusion personalization

Use the same image-caption format for instance images. Include your subject identifier in the captions. Set `--prior-data` to a second manifest containing class images and captions to enable prior preservation.

```bash
dplora-train-sd \
  --base-model models/sd15 --personalize \
  --data data/subject/instances.jsonl --prior-data data/subject/classes.jsonl \
  --output-dir outputs/subject \
  --rank 8 --branches 4 --precision bf16 --steps 800
```

## Causal language model fine-tuning

Use a Transformers causal LM checkpoint and its tokenizer. The default target layers match Llama 2 attention and MLP projections. Pass `--targets` with linear module names for other architectures. Model loads use the architecture implemented in Transformers.

### Training data and evaluation benchmarks

| Task | Training data | Evaluation benchmark |
| --- | --- | --- |
| Dialogue | [WizardLM Evol-Instruct](https://huggingface.co/datasets/WizardLMTeam/WizardLM_evol_instruct_70k), 52,000 examples | [MT-Bench](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge/data/mt_bench) |
| Math | [MetaMathQA](https://huggingface.co/datasets/meta-math/MetaMathQA), 100,000 examples | [GSM8K](https://huggingface.co/datasets/openai/gsm8k), `main` configuration, `test` split |
| Code | [CodeFeedback Filtered Instruction](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction), 100,000 examples | [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval), `test` split |

Run the preparation command for the task you want to train. It downloads the source file from the corresponding Hub repository and writes a local `train.jsonl`. The preset selects eligible rows in source order, filters by token length using the base tokenizer, keeps the GSM-derived math examples, and keeps the first fenced code block in each eligible code response. Use `--source /path/to/file` to load the original JSON or JSONL file from a local checkout.

```bash
dplora-prepare-data wizardlm --tokenizer models/llama-2-7b --output-dir data/wizardlm
dplora-prepare-data metamath --tokenizer models/llama-2-7b --output-dir data/metamath
dplora-prepare-data codefeedback --tokenizer models/llama-2-7b --output-dir data/codefeedback
```

Use the benchmark sets for evaluation after training. MT-Bench publishes its prompts as `question.jsonl`. GSM8K and HumanEval can be loaded with the optional `datasets` package.

```python
from datasets import load_dataset

gsm8k = load_dataset("openai/gsm8k", "main", split="test")
humaneval = load_dataset("openai/openai_humaneval", split="test")
```

### Training

The following command uses the MetaMathQA preset. For WizardLM, use `data/wizardlm/train.jsonl` with `--max-length 1024`. For CodeFeedback, use `data/codefeedback/train.jsonl` with `--max-length 1024` and `--rank 64 --branches 4` for the reported HumanEval configuration.

```bash
dplora-train-llm \
  --base-model models/llama-2-7b \
  --data data/metamath/train.jsonl \
  --output-dir outputs/math \
  --rank 32 --branches 8 --learning-rate 1e-5 --max-length 512 \
  --precision bf16 --batch-size 2 --grad-accum 64 --epochs 3 \
  --gradient-checkpointing
```

For distributed LLM training use `accelerate launch --multi_gpu --num_processes 8 -m dplora.train_llm` with the same arguments and adjust `--grad-accum` for the desired global batch size. Use `--seed` to set the training seed. To check either training command on a GPU with fewer resources, use `--batch-size 1 --grad-accum 1 --rank 2 --branches 2 --steps 2`.

Custom data can use `prompt` and `response`, `instruction` and `output` with optional `input`, or `query` and `response` in a JSON array or JSONL file. Use `--template plain` for already formatted prompts. Models with a tokenizer chat template can use `messages` records ending in an assistant reply. The loss supervises the final reply and masks the prompt and padding tokens.

## Inference

Each training run writes a compact adapter to `adapter/` and the trainable branches to `branches/`. The inference command takes the training output directory and automatically loads its compact adapter on top of the original base model. Use `--base-model` if the base checkpoint moved after training.

### Stable Diffusion

```bash
dplora-infer --run-dir outputs/realistic \
  --prompt "A forest path in autumn" \
  --image-output outputs/forest.png
```

### Causal language models

```bash
dplora-infer --run-dir outputs/math \
  --prompt "What is the sum of 12 and 30?"
```

The LLM command uses the training prompt template by default. Pass `--template chat` for models fine-tuned with `messages` records. Use `--local-files-only` when running offline.

## Citation

```bibtex
@article{zeng2026dplora,
  title   = {DPLoRA: Stable Diffusion Model distillation via Dynamic Parallel LoRA branches},
  author  = {Zeng, Weibin and Kong, Yan and Wu, Fuzhang and Ren, Youheng and Shen, Sicheng and Fan, Yuqing and Dong, Weiming},
  journal = {Pattern Recognition},
  volume  = {180},
  pages   = {114420},
  year    = {2026},
  doi     = {10.1016/j.patcog.2026.114420}
}
```
