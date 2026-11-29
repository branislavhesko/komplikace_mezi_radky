"""Fine-tune d1-3B on patient timelines with Unsloth, LoRA and TRL.

From the repository root, in a separate CUDA Python environment:
    python -m pip install -r src/training/requirements-decision.txt
    python -m src.training.train_decision
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from shutil import copyfile

DEFAULT_SYNTHETIC_DATA = ["data/parquet_martin", "data/parquet_synth_vaclav1", "data/parquet_martin_severe"]


def evaluate(model, tokenizer, prompt_tools, question, examples, max_length, *, name, cutoff_day=None, split_name="held-out"):
    from tqdm import tqdm

    from src.datasets.dataset import CLASSES
    from src.datasets.decision_dataset import has_postoperative_notes
    from src.modeling.decision_d1 import encode_prompt, grade_probabilities
    from src.training.trainer import classification_metrics

    actual, predictions = [], []
    horizon = "pre-report" if cutoff_day is None else f"D+{cutoff_day}"
    for example in tqdm(examples, desc=f"{name} model on {horizon} {split_name} patients"):
        timeline = example.timeline if cutoff_day is None else example.cutoff_timelines.get(cutoff_day)
        if not timeline or not has_postoperative_notes(timeline):
            continue
        prompt_ids = encode_prompt(tokenizer, prompt_tools, timeline, question, max_length)
        probabilities = grade_probabilities(model, tokenizer, prompt_tools, question, prompt_ids)
        prediction = max(probabilities, key=probabilities.__getitem__)
        actual.append(example.class_id)
        predictions.append(CLASSES[prediction])
    return {**classification_metrics(actual, predictions), "withheld": len(examples) - len(actual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data", nargs="*", default=DEFAULT_SYNTHETIC_DATA,
        help="Additional synthetic training Parquets, directories or globs.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/decision-d1"))
    parser.add_argument("--max-length", type=int, default=2048, help="Total token budget including the answer.")
    parser.add_argument("--epochs", type=float, default=10)
    parser.add_argument("--max-steps", type=int, default=-1, help="Override epochs for a short training run.")
    parser.add_argument(
        "--augment-at-day", type=int, action="append", metavar="DAY",
        help="Add a postoperative cutoff view. Repeat for multiple days.",
    )
    parser.add_argument(
        "--train-at-cutoff", action="store_true",
        help="Train only on the cutoff timeline. Requires exactly one --augment-at-day.",
    )
    parser.add_argument("--resume-from-checkpoint", type=Path, help="Resume from a checkpoint in the run's output directory.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--load-in-16bit", action="store_true", help="Use 16-bit base weights. Default is 4-bit.")
    parser.add_argument("--data-only", action="store_true", help="Check and summarize the patient split.")
    args = parser.parse_args()
    if args.max_length < 3 or not math.isfinite(args.epochs) or args.epochs <= 0 or args.max_steps == 0:
        parser.error("Use a positive epoch count, at least 3 tokens and a nonzero step limit.")
    cutoff_days = tuple(sorted(set(args.augment_at_day or [])))
    if cutoff_days and cutoff_days[0] < 1:
        parser.error("--augment-at-day requires D+1 or later.")
    if args.train_at_cutoff and len(cutoff_days) != 1:
        parser.error("--train-at-cutoff requires exactly one cutoff day.")
    validation_cutoff = cutoff_days[-1] if cutoff_days else None
    alternate_timelines = bool(cutoff_days) and not args.train_at_cutoff

    checkpoint_dir = args.output_dir / "checkpoints"
    config_path = args.output_dir / "run_config.json"
    resume = args.resume_from_checkpoint
    saved_config = None
    if not args.data_only:
        if resume:
            if resume.resolve().parent != checkpoint_dir.resolve() or not all(
                (resume / file).is_file()
                for file in ("trainer_state.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt")
            ) or not config_path.is_file():
                parser.error("Resume from a complete checkpoint in --output-dir/checkpoints.")
            saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        elif args.output_dir.exists() and (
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
        from transformers import AutoModelForImageTextToText, AutoTokenizer, TrainerCallback
        from trl import SFTConfig, SFTTrainer

    from src.datasets.dataset import CLASSES, ID2CLASS
    from src.datasets.decision_dataset import has_postoperative_notes, load_decision_splits

    train, validation, held_out = load_decision_splits(args.data, cutoff_days=cutoff_days)
    examples = train + validation + held_out
    for cutoff in cutoff_days:
        count = sum(cutoff in example.cutoff_timelines for example in examples)
        print(f"D+{cutoff} augmentation: {count}/{len(examples)} eligible timelines.", flush=True)
    splits = (("Train", train), ("Validation", validation), ("Held out", held_out))
    for name, split in splits:
        counts = Counter(ID2CLASS[example.class_id] for example in split)
        print(f"{name}: {len(split)} patients | " + ", ".join(f"{grade}={counts[grade]}" for grade in CLASSES))
    if args.train_at_cutoff:
        counts = Counter(ID2CLASS[example.class_id] for example in train if validation_cutoff in example.cutoff_timelines)
        print(f"D+{validation_cutoff} training: {sum(counts.values())} patients | "
              + ", ".join(f"{grade}={counts[grade]}" for grade in CLASSES))
        if not counts:
            parser.error("No training patients have an eligible cutoff timeline.")
    if args.data_only:
        return

    from src.modeling.decision_d1 import MODEL_ID, grade_question, load_prompt_tools, training_row

    snapshot = Path(snapshot_download(
        MODEL_ID,
        revision=saved_config["model_revision"] if saved_config else None,
        allow_patterns=["prompt.py", "LICENSE"],
    ))
    revision = snapshot.name
    data_hash = sha256()
    for example in examples:
        record = (example.patient_id, example.class_id, example.timeline)
        if cutoff_days:
            record += (example.cutoff_timelines,)
        data_hash.update(json.dumps(record, ensure_ascii=False).encode("utf-8"))
        data_hash.update(b"\n")
    run_config = {
        "model_id": MODEL_ID,
        "model_revision": revision,
        "seed": args.seed,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "max_length": args.max_length,
        "load_in_16bit": args.load_in_16bit,
        "dataset_sha256": data_hash.hexdigest(),
        "patients": {name: [example.patient_id for example in split] for name, split in splits},
    }
    if cutoff_days:
        run_config["augmentation_cutoff_days"] = list(cutoff_days)
    if args.train_at_cutoff:
        run_config["train_at_cutoff"] = True
    if saved_config is not None and run_config != saved_config:
        parser.error("Resume with the original run settings and patient split.")
    if saved_config is None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    prompt_path = snapshot / "prompt.py"
    prompt_tools = load_prompt_tools(prompt_path)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    rng = random.Random(args.seed)
    question = grade_question(prompt_tools)

    def make_dataset(examples, *, shuffle_options=False):
        rows = []
        for index, example in enumerate(examples):
            row_question = grade_question(prompt_tools, rng.sample(list(CLASSES), len(CLASSES))) if shuffle_options else question
            grade = ID2CLASS[example.class_id]
            use_cutoff = validation_cutoff is not None and (args.train_at_cutoff or not shuffle_options)
            timeline = example.cutoff_timelines.get(validation_cutoff) if use_cutoff else example.timeline
            if not timeline or not has_postoperative_notes(timeline):
                continue
            row = training_row(tokenizer, prompt_tools, timeline, row_question, grade, args.max_length)
            if shuffle_options and alternate_timelines:
                row["cutoff_rows"] = [
                    training_row(tokenizer, prompt_tools, view, row_question, grade, args.max_length)
                    for view in example.cutoff_timelines.values()
                ]
                row["cutoff_phase"] = index
            rows.append(row)
        return Dataset.from_list(rows)

    train_dataset = make_dataset(train, shuffle_options=True)
    validation_dataset = make_dataset(validation)
    if not len(train_dataset) or not len(validation_dataset):
        parser.error("Training and validation require examples with dated postoperative notes.")
    print(f"Eligible for fitting: {len(train_dataset)} train, {len(validation_dataset)} validation.", flush=True)
    class ValidationGrades(TrainerCallback):
        def on_evaluate(self, training_args, state, control, model, **kwargs):
            FastVisionModel.for_inference(model)
            try:
                scores = evaluate(
                    model, tokenizer, prompt_tools, question, validation, args.max_length,
                    name="Fine-tuned", cutoff_day=validation_cutoff, split_name="validation",
                )
            finally:
                FastVisionModel.for_training(model)
            # The trainer logs eval_loss before dispatching on_evaluate.
            state.log_history[-1].update(
                eval_accuracy=scores["accuracy"],
                eval_macro_f1=scores["macro_f1"],
                eval_withheld=scores["withheld"],
                eval_per_class=scores["per_class"],
            )
            horizon = f"D+{validation_cutoff}" if validation_cutoff is not None else "pre-report"
            print(
                f"Epoch {state.epoch:g} validation ({horizon}): accuracy={scores['accuracy']:.1%}, "
                f"macro F1={scores['macro_f1']:.1%}, withheld={scores['withheld']}",
                flush=True,
            )

    callbacks = [ValidationGrades()]
    extra_config = {}
    collate = None
    if alternate_timelines:
        from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

        class AlternateTimelines(TrainerCallback):
            epoch = 0

            def on_epoch_begin(self, args, state, control, **kwargs):
                self.epoch = int(state.epoch or 0)

        alternate = AlternateTimelines()
        callbacks.append(alternate)
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        pad_batch = DataCollatorForLanguageModeling(pad_token_id=pad_token_id)

        def collate(rows):
            selected = []
            for row in rows:
                variants = row.get("cutoff_rows", [])
                phase = (row.get("cutoff_phase", 0) + alternate.epoch) % (len(variants) + 1)
                selected.append(variants[phase - 1] if phase else row)
            return pad_batch(selected)

        # Rows are already tokenized and the collator needs the alternate view.
        extra_config = {"dataset_kwargs": {"skip_prepare_dataset": True}, "remove_unused_columns": False}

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
    model.peft_config["default"].revision = revision
    FastVisionModel.for_training(model)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        callbacks=callbacks,
        data_collator=collate,
        args=SFTConfig(
            output_dir=str(checkpoint_dir),
            max_length=args.max_length,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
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
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            prediction_loss_only=True,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            report_to="none",
            **extra_config,
        ),
    )
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    validation_results = {
        "epochs_completed": trainer.state.epoch,
        "best_loss": trainer.state.best_metric,
        "history": [entry for entry in trainer.state.log_history if "eval_loss" in entry],
    }
    print(f"Selected checkpoint: {trainer.state.best_model_checkpoint}", flush=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    copyfile(prompt_path, args.output_dir / "prompt.py")
    copyfile(snapshot / "LICENSE", args.output_dir / "LICENSE")
    del trainer
    torch.cuda.empty_cache()

    FastVisionModel.for_inference(model)
    shared_validation = evaluate(
        model, tokenizer, prompt_tools, question, validation, args.max_length,
        name="Fine-tuned", split_name="validation",
    )
    validation_results["shared_pre_report"] = shared_validation
    print(
        f"Shared validation: accuracy={shared_validation['accuracy']:.1%}, "
        f"macro F1={shared_validation['macro_f1']:.1%}"
    )
    with model.disable_adapter():
        baseline = evaluate(model, tokenizer, prompt_tools, question, held_out, args.max_length, name="Base")
        cutoff_metrics = {
            cutoff: {"baseline": evaluate(
                model, tokenizer, prompt_tools, question, held_out, args.max_length, name="Base", cutoff_day=cutoff
            )}
            for cutoff in cutoff_days
        }
    fine_tuned = evaluate(model, tokenizer, prompt_tools, question, held_out, args.max_length, name="Fine-tuned")
    for name, metrics in (("Base", baseline), ("Fine-tuned", fine_tuned)):
        print(f"{name}: accuracy={metrics['accuracy']:.1%}, macro F1={metrics['macro_f1']:.1%}")
    for cutoff, cutoff_result in cutoff_metrics.items():
        cutoff_result["fine_tuned"] = evaluate(
            model, tokenizer, prompt_tools, question, held_out, args.max_length, name="Fine-tuned", cutoff_day=cutoff
        )
        for name, key in (("Base", "baseline"), ("Fine-tuned", "fine_tuned")):
            metrics = cutoff_result[key]
            print(f"{name} D+{cutoff}: accuracy={metrics['accuracy']:.1%}, macro F1={metrics['macro_f1']:.1%}, "
                  f"withheld={metrics['withheld']}")
    with (args.output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump({
            "seed": args.seed,
            "max_length": args.max_length,
            "class_ids": CLASSES,
            "held_out_patient_ids": [example.patient_id for example in held_out],
            "validation": validation_results,
            "baseline": baseline,
            "fine_tuned": fine_tuned,
            **({"cutoffs": cutoff_metrics} if cutoff_metrics else {}),
        }, file, indent=2)


if __name__ == "__main__":
    main()
