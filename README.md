# DPLoRA

Official implementation of **DPLoRA: Stable Diffusion Model distillation via Dynamic Parallel LoRA branches**.

## Requirements

Linux, Python 3.11, and an NVIDIA GPU with a CUDA 12.4-compatible driver.

```bash
pip install -r requirements.txt
```

## Stable Diffusion distillation

### Models

Download [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and the paper's [Realistic Vision V4.0](https://huggingface.co/SG161222/Realistic_Vision_V4.0_noVAE) teacher.

```bash
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 --local-dir models/sd15
hf download SG161222/Realistic_Vision_V4.0_noVAE --local-dir models/realistic-vision
```

For the other paper teachers, replace the download ID with `stablediffusionapi/yesmix-v35` or `stablediffusionapi/disneypixar` and point `--teacher-model` to that teacher's download directory.

### Training data

Download [LAION-220k](https://huggingface.co/datasets/laion/220k-GPT4Vision-captions-from-LIVIS) and its images with the command below. It writes `data/laion/train.jsonl` for training.

```bash
dplora-prepare-data laion --output-dir data/laion
```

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

## Causal language model fine-tuning

### Model

Request access to [Llama 2 7B](https://huggingface.co/meta-llama/Llama-2-7b-hf), and set `HF_TOKEN` before downloading the checkpoint and tokenizer.

```bash
hf download meta-llama/Llama-2-7b-hf --local-dir models/llama-2-7b
```

### Training data

Each command downloads the dataset from the Hub and writes `train.jsonl`.

```bash
dplora-prepare-data wizardlm --tokenizer models/llama-2-7b --output-dir data/wizardlm
dplora-prepare-data metamath --tokenizer models/llama-2-7b --output-dir data/metamath
dplora-prepare-data codefeedback --tokenizer models/llama-2-7b --output-dir data/codefeedback
```

### Training

For WizardLM, use `data/wizardlm/train.jsonl` and `--max-length 1024`. For CodeFeedback, use `data/codefeedback/train.jsonl` with `--max-length 1024 --rank 64 --branches 4`.

```bash
dplora-train-llm \
  --base-model models/llama-2-7b \
  --data data/metamath/train.jsonl \
  --output-dir outputs/math \
  --rank 32 --branches 8 --learning-rate 1e-5 --max-length 512 \
  --precision bf16 --batch-size 2 --grad-accum 64 --epochs 3 \
  --gradient-checkpointing
```

## Multi-GPU training

Replace the training executable with `accelerate launch --multi_gpu --num_processes 8 -m dplora.train_sd` or `accelerate launch --multi_gpu --num_processes 8 -m dplora.train_llm`. To preserve the examples' global batch sizes, set `--grad-accum 1` for SD or `--grad-accum 8` for the LLM when using eight GPUs.

## Inference

`dplora-infer` loads `adapter/` from the run directory onto the original base. Pass `--base-model` if the checkpoint moved.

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
