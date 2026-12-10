"""Prepare local training manifests from the datasets used in the paper."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlparse
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

SOURCES = {
    "laion": ("laion/220k-GPT4Vision-captions-from-LIVIS", "lvis_caption_url.parquet"),
    "wizardlm": ("WizardLMTeam/WizardLM_evol_instruct_70k", "alpaca_evol_instruct_70k.json"),
    "metamath": ("meta-math/MetaMathQA", "MetaMathQA-395K.json"),
    "codefeedback": ("m-a-p/CodeFeedback-Filtered-Instruction", "CodeFeedback-Filtered-Instruction.jsonl"),
}

TEXT_PRESETS = {
    "wizardlm": ("instruction", "output", 52_000, 1024),
    "metamath": ("query", "response", 100_000, 512),
    "codefeedback": ("query", "answer", 100_000, 1024),
}


def source_records(path):
    with path.open(encoding="utf-8") as source:
        if path.suffix == ".jsonl":
            yield from (json.loads(line) for line in source if line.strip())
        else:
            yield from json.load(source)


def prepare_text(args, source, manifest):
    from transformers import AutoTokenizer

    from .train_llm import ALPACA

    prompt_key, answer_key, limit, max_length = TEXT_PRESETS[args.dataset]
    limit = args.limit or limit
    max_length = args.max_length or max_length
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    accepted = 0
    for row in source_records(source):
        prompt, answer = row[prompt_key], row[answer_key]
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(answer, str) or not answer.strip():
            continue
        if args.dataset == "metamath" and "GSM" not in row["type"]:
            continue
        if args.dataset == "codefeedback":
            before, opening, after = answer.partition(chr(96) * 3)
            if not opening:
                continue
            answer = before + opening + after.partition(opening)[0] + opening
        text = ALPACA.format(instruction=prompt)
        length = len(tokenizer.encode(text, add_special_tokens=False))
        length += len(tokenizer.encode(answer, add_special_tokens=False))
        length += int(tokenizer.bos_token_id is not None) + int(tokenizer.eos_token_id is not None)
        if length > max_length:
            continue
        manifest.write(json.dumps({"instruction": prompt, "output": answer}, ensure_ascii=False) + "\n")
        accepted += 1
        if accepted == limit:
            break
    if accepted < limit:
        print(f"Found {accepted:,} examples that meet the filters (requested {limit:,}).")
    return accepted


def image_bytes(row, root):
    embedded = row.get("image")
    if isinstance(embedded, dict):
        embedded = embedded.get("bytes")
    if isinstance(embedded, bytes):
        return embedded
    url = row["url"]
    parsed = urlparse(url)
    if root is not None:
        parts = Path(parsed.path)
        local = root / parts.name
        if not local.is_file():
            local = root / parts.parent.name / parts.name
        return local.read_bytes()
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Expected an HTTP image URL")
    max_size = 32 * 1024 * 1024
    with urlopen(url, timeout=15) as response:
        blob = response.read(max_size + 1)
    if len(blob) > max_size:
        raise ValueError("Image exceeds the download size limit")
    return blob


def prepare_laion(args, source, manifest):
    from PIL import Image
    from pyarrow.parquet import ParquetFile

    parquet = ParquetFile(source)
    fields = parquet.schema_arrow.names
    if args.caption_field not in fields or not set(fields) & {"image", "url"}:
        raise ValueError("Expected a caption column and an image or URL column in the LAION Parquet file")
    columns = [key for key in ("image", "url", args.caption_field) if key in fields]
    destination = args.output_dir / "images"
    destination.mkdir(parents=True, exist_ok=True)

    def prepare(row):
        caption = row[args.caption_field]
        if not isinstance(caption, str) or not caption.strip():
            return None
        url = row.get("url")
        try:
            blob = None if isinstance(url, str) and url else image_bytes(row, args.image_root)
            key = hashlib.sha256(url.encode() if blob is None else blob).hexdigest()
            target = destination / key[:2] / f"{key}.jpg"
            if not target.is_file():
                if blob is None:
                    blob = image_bytes(row, args.image_root)
                with Image.open(io.BytesIO(blob)) as image:
                    rgb = image.convert("RGB")
                target.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=target.parent, delete=False) as output:
                    temporary = Path(output.name)
                    try:
                        rgb.save(output, format="JPEG", quality=95)
                        output.flush()
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
        except (OSError, ValueError, KeyError, TypeError, Image.DecompressionBombError):
            return None
        return {"image": target.relative_to(args.output_dir).as_posix(), "caption": caption}

    accepted = skipped = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for batch in parquet.iter_batches(batch_size=32, columns=columns):
            rows = batch.to_pylist()
            if args.limit:
                rows = rows[:args.limit - accepted]
            for record in executor.map(prepare, rows):
                if record is None:
                    skipped += 1
                else:
                    manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                    accepted += 1
            if accepted == args.limit:
                break
    print(f"Skipped {skipped:,} records with missing images, unreadable images, or empty captions.")
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=list(SOURCES))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source", type=Path, help="Use a local copy of the source dataset file")
    parser.add_argument("--revision", help="Hub dataset revision")
    parser.add_argument("--tokenizer", help="Base LM tokenizer used for text length filtering")
    parser.add_argument("--max-length", type=int, help="Override the text preset token limit")
    parser.add_argument("--limit", type=int, help="Limit the number of accepted examples")
    parser.add_argument("--caption-field", default="short_caption", help="LAION caption column")
    parser.add_argument("--image-root", type=Path, help="Read LAION images from a local COCO image directory")
    parser.add_argument("--workers", type=int, default=8, help="Parallel image loading workers")
    args = parser.parse_args()
    if args.dataset != "laion" and not args.tokenizer:
        parser.error("--tokenizer is required for language datasets")
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Workers and example limit must be positive")
    if args.max_length is not None and args.max_length < 2:
        parser.error("--max-length must be at least 2")

    repo, filename = SOURCES[args.dataset]
    source = args.source or Path(hf_hub_download(
        repo_id=repo, filename=filename, repo_type="dataset", revision=args.revision,
    ))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporary = args.output_dir / ".train.jsonl.tmp"
    output = args.output_dir / "train.jsonl"
    prepare = prepare_laion if args.dataset == "laion" else prepare_text
    try:
        with temporary.open("w", encoding="utf-8") as manifest:
            count = prepare(args, source, manifest)
        if count == 0:
            raise ValueError("No training records could be prepared")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {count:,} training records to {output}")


if __name__ == "__main__":
    main()
