"""Load a trained summarization checkpoint and generate summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"


def find_latest_checkpoint(results_dir: Path) -> Path:
    """Return the newest checkpoint directory under results/."""
    checkpoints = []
    for path in results_dir.glob("checkpoint-*"):
        if not path.is_dir():
            continue
        try:
            step = int(path.name.split("-")[-1])
        except ValueError:
            continue
        checkpoints.append((step, path))

    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint directories found under: {results_dir}")

    checkpoints.sort(key=lambda item: item[0])
    return checkpoints[-1][1]


def load_model(model_path: str | Path):
    """Load tokenizer and model from a fine-tuned checkpoint."""
    checkpoint_path = Path(model_path)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def summarize_text(
    text: str,
    tokenizer,
    model,
    device,
    max_input_length: int = 512,
    max_summary_length: int = 64,
    num_beams: int = 4,
) -> str:
    """Generate one summary from a news article."""
    prompt = "summarize: " + text.strip()
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_length,
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **encoded,
            max_length=max_summary_length,
            num_beams=num_beams,
            early_stopping=True,
        )

    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a fine-tuned T5 checkpoint and generate a summary."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Checkpoint directory. Defaults to the latest folder under results/.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="News article text to summarize. If omitted, you will be prompted.",
    )
    parser.add_argument(
        "--max-input-length",
        type=int,
        default=512,
        help="Maximum token length for the source article.",
    )
    parser.add_argument(
        "--max-summary-length",
        type=int,
        default=64,
        help="Maximum token length for the generated summary.",
    )
    parser.add_argument(
        "--num-beams",
        type=int,
        default=4,
        help="Beam search width for generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint is not None
        else find_latest_checkpoint(DEFAULT_RESULTS_DIR)
    )

    tokenizer, model, device = load_model(checkpoint_path)

    text = args.text
    if text is None:
        text = input("Enter an English news article: ").strip()

    if not text:
        raise ValueError("Input text is empty.")

    summary = summarize_text(
        text=text,
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_input_length=args.max_input_length,
        max_summary_length=args.max_summary_length,
        num_beams=args.num_beams,
    )

    print(f"Using checkpoint: {checkpoint_path}")
    print(f"Device: {device}")
    print("Summary:")
    print(summary)


if __name__ == "__main__":
    main()
