"""Fine-tune d1-3B on patient timelines with Unsloth, LoRA and TRL.

From the repository root, in a separate CUDA Python environment:
    python -m pip install -r src/training/requirements-decision.txt
    python -m src.training.train_decision --data data/parquet
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from shutil import copyfile


def evaluate(model, tokenizer, prompt_tools, question, examples, max_length):
    from tqdm import tqdm

    from src.datasets.dataset import CLASSES
    from src.modeling.decision_d1 import encode_prompt, grade_probabilities
    from src.training.trainer import classification_metrics

    actual, predictions = [], []
    for example in tqdm(examples, desc="Grading held-out patients"):
        prompt_ids = encode_prompt(tokenizer, prompt_tools, example.timeline, question, max_length)
        probabilities = grade_probabilities(model, tokenizer, prompt_tools, question, prompt_ids)
        prediction = max(probabilities, key=probabilities.__getitem__)
        actual.append(example.class_id)
        predictions.append(CLASSES[prediction])
    return classification_metrics(actual, predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", nargs="+", default=["data/parquet"], help="Patient Parquet files, directories or globs.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/decision-d1"))
    parser.add_argument("--max-length", type=int, default=2048, help="Total token budget including the answer.")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1, help="Override epochs for a short training run.")
    parser.add_argument("--held-out-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--load-in-16bit", action="store_true", help="Use 16-bit base weights. Default is 4-bit.")
    parser.add_argument("--data-only", action="store_true", help="Check and summarize the patient split.")
    args = parser.parse_args()
    if args.max_length < 3 or args.epochs <= 0 or args.max_steps == 0:
        parser.error("Use a positive epoch count, at least 3 tokens and a nonzero step limit.")

    if not args.data_only:
        if args.output_dir.exists() and (
            not args.output_dir.is_dir() or any(args.output_dir.iterdir())
        ):
            parser.error("Choose an empty output directory.")
        try:
            import torch
        except ModuleNotFoundError as error:
            if error.name != "torch":
                raise
            parser.error("Install CUDA-enabled PyTorch and src/training/requirements-decision.txt.")

        if not torch.cuda.is_available():
            parser.error("Training requires a CUDA-enabled PyTorch environment.")
        # Unsloth must be imported before Transformers and TRL.
        from unsloth import FastVisionModel
        from datasets import Dataset
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        from trl import SFTConfig, SFTTrainer

    from src.datasets.dataset import CLASSES, ID2CLASS
    from src.datasets.decision_dataset import load_decision_examples, split_decision_examples

    examples = load_decision_examples(args.data)
    train, held_out = split_decision_examples(examples, args.held_out_ratio, args.seed)
    for name, split in (("Train", train), ("Held out", held_out)):
        counts = Counter(ID2CLASS[example.class_id] for example in split)
        print(f"{name}: {len(split)} patients | " + ", ".join(f"{grade}={counts[grade]}" for grade in CLASSES))
    if args.data_only:
        return

    from src.modeling.decision_d1 import MODEL_ID, grade_question, load_prompt_tools, training_row

    snapshot = Path(snapshot_download(MODEL_ID, allow_patterns=["prompt.py", "LICENSE"]))
    revision = snapshot.name
    prompt_path = snapshot / "prompt.py"
    prompt_tools = load_prompt_tools(prompt_path)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    rng = random.Random(args.seed)
    train_dataset = Dataset.from_list([
        training_row(
            tokenizer,
            prompt_tools,
            example.timeline,
            grade_question(prompt_tools, rng.sample(list(CLASSES), len(CLASSES))),
            ID2CLASS[example.class_id],
            args.max_length,
        )
        for example in train
    ])

    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    model, _ = FastVisionModel.from_pretrained(
        model_name=MODEL_ID,
        revision=revision,
        auto_model=AutoModelForImageTextToText,
        max_seq_length=args.max_length,
        dtype=torch.bfloat16 if bf16 else torch.float16,
        load_in_4bit=not args.load_in_16bit,
        use_exact_model_name=True,
    )
    model = FastVisionModel.get_peft_model(
        model,
        r=16,
        target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|out_proj|in_proj|w1|w2|w3)",
        lora_alpha=32,
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    FastVisionModel.for_training(model)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        args=SFTConfig(
            output_dir=str(args.output_dir),
            max_length=args.max_length,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=16,
            warmup_steps=0 if args.max_steps == 1 else 0.05,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=2e-4,
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            bf16=bf16,
            fp16=not bf16,
            seed=args.seed,
            save_strategy="no",
            report_to="none",
        ),
    )
    trainer.train()
    model.peft_config["default"].revision = revision
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    copyfile(prompt_path, args.output_dir / "prompt.py")
    copyfile(snapshot / "LICENSE", args.output_dir / "LICENSE")
    del trainer
    torch.cuda.empty_cache()

    FastVisionModel.for_inference(model)
    question = grade_question(prompt_tools)
    with model.disable_adapter():
        baseline = evaluate(model, tokenizer, prompt_tools, question, held_out, args.max_length)
    fine_tuned = evaluate(model, tokenizer, prompt_tools, question, held_out, args.max_length)
    for name, metrics in (("Base", baseline), ("Fine-tuned", fine_tuned)):
        print(f"{name}: accuracy={metrics['accuracy']:.1%}, macro F1={metrics['macro_f1']:.1%}")
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump({
            "seed": args.seed,
            "max_length": args.max_length,
            "class_ids": CLASSES,
            "held_out_patient_ids": [example.patient_id for example in held_out],
            "baseline": baseline,
            "fine_tuned": fine_tuned,
        }, file, indent=2)


if __name__ == "__main__":
    main()
