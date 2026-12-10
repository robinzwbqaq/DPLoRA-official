"""Supervised DPLoRA fine-tuning for causal language models."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .layers import inject
from .training import arguments, dataloader, json_records, setup, train, weight_dtype

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]

ALPACA = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)


def encode(row, tokenizer, max_length, template):
    if "messages" in row:
        messages = row["messages"]
        if not isinstance(messages, list) or len(messages) < 2 or messages[-1].get("role") != "assistant":
            raise ValueError("A messages record must end with an assistant response")
        prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
        full = tokenizer.apply_chat_template(messages, tokenize=True)
        if full[:len(prefix)] != prefix:
            raise ValueError("The tokenizer chat template must preserve the assistant prompt prefix")
        answer = full[len(prefix):]
    else:
        prompt = row.get("prompt", row.get("instruction", row.get("query")))
        response = row.get("response", row.get("output"))
        if not isinstance(prompt, str) or not isinstance(response, str) or not response.strip():
            raise ValueError("Each record needs prompt/response, instruction/output, query/response, or messages")
        if row.get("input"):
            prompt = f"{prompt}\n\n{row['input']}"
        if template == "alpaca":
            prompt = ALPACA.format(instruction=prompt)
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        if tokenizer.bos_token_id is not None:
            prefix = [tokenizer.bos_token_id] + prefix
        answer = tokenizer.encode(response, add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            answer.append(tokenizer.eos_token_id)
    if not prefix or not answer:
        raise ValueError("Each example needs at least one prompt token and one response token")
    prefix = prefix[:max_length - 1]
    answer = answer[:max_length - len(prefix)]
    return {"input_ids": prefix + answer, "labels": [-100] * len(prefix) + answer}


def main():
    parser = arguments(__doc__)
    parser.set_defaults(warmup_ratio=0.03, schedule="cosine", weight_decay=0.0)
    parser.add_argument("--data", required=True, help="Local JSON or JSONL training records")
    parser.add_argument("--targets", nargs="+", default=TARGETS)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--template", choices=["plain", "alpaca"], default="alpaca")
    args = parser.parse_args()
    if args.max_length < 2:
        parser.error("--max-length must be at least 2")
    accelerator = setup(parser, args)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=args.local_files_only)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        parser.error("The tokenizer must define a pad or EOS token")
    dataset = [encode(row, tokenizer, args.max_length, args.template) for row in json_records(args.data)]

    def collate(rows):
        length = max(len(row["input_ids"]) for row in rows)
        return {
            "input_ids": torch.tensor([row["input_ids"] + [pad] * (length - len(row["input_ids"])) for row in rows]),
            "labels": torch.tensor([row["labels"] + [-100] * (length - len(row["labels"])) for row in rows]),
            "attention_mask": torch.tensor([[1] * len(row["input_ids"]) + [0] * (length - len(row["input_ids"])) for row in rows]),
        }

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=weight_dtype(args.precision), local_files_only=args.local_files_only
    )
    if args.max_length > getattr(model.config, "max_position_embeddings", args.max_length):
        parser.error("--max-length exceeds the model context length")
    model.config.use_cache = False
    inject(model, args.targets, args.rank, args.branches, args.scale, args.dropout)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    train(
        accelerator, args, model, dataloader(dataset, args, collate), optimizer,
        lambda model, batch: model(**batch).loss,
        lambda model: {"model": model}, "llm",
    )


if __name__ == "__main__":
    main()
