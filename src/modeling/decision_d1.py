"""D1 prompt preparation and answer-slot scoring for Clavien–Dindo grades."""

import importlib.util
from pathlib import Path
import sys

from src.datasets.dataset import CLASSES
from src.datasets.decision_dataset import has_postoperative_notes


MODEL_ID = "LiquidAI/d1-3B"
# Grades I–V follow Dindo et al., 2004 (doi:10.1097/01.sla.0000133083.54934.ae).
GRADE_DESCRIPTIONS = {
    "NO ISSUE": "No postoperative complication",
    "I": (
        "Grade I — complication managed without surgery, endoscopy, radiology, or drugs "
        "beyond antiemetics, antipyretics, analgesics, diuretics, and electrolytes. "
        "Physiotherapy and bedside opening of an infected wound are included."
    ),
    "II": "Grade II — complication requiring pharmacological treatment beyond grade I, transfusion, or parenteral nutrition",
    "IIIa": "Grade IIIa — surgical, endoscopic, or radiological intervention without general anesthesia",
    "IIIb": "Grade IIIb — surgical, endoscopic, or radiological intervention under general anesthesia",
    "IVa": "Grade IVa — life-threatening complication requiring intensive care with single-organ dysfunction",
    "IVb": "Grade IVb — life-threatening complication requiring intensive care with multiple-organ dysfunction",
    "V": "Grade V — death of the patient",
}


def load_prompt_tools(path: Path):
    spec = importlib.util.spec_from_file_location("decision_d1_prompt", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load D1 prompt helpers from {path}")
    prompt_tools = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = prompt_tools
    spec.loader.exec_module(prompt_tools)
    return prompt_tools


def grade_question(prompt_tools, grades=tuple(CLASSES)):
    return prompt_tools.as_question({
        "type": "choice",
        "instructions": "Predict the final Clavien–Dindo grade from the available patient timeline.",
        "criteria": {grade: GRADE_DESCRIPTIONS[grade] for grade in grades},
    })


def encode_prompt(tokenizer, prompt_tools, timeline: str, question, max_length: int) -> list[int]:
    """Fit the newest notes while preserving the question and both completion tokens."""
    if not has_postoperative_notes(timeline):
        raise ValueError("Insufficient postoperative notes. A grade requires a dated note from D+1 or later.")
    budget = max_length - 2

    def encode(text: str) -> list[int]:
        prompt = prompt_tools.render(tokenizer, text, question, bos=tokenizer.bos_token or "")
        return tokenizer.encode(prompt, add_special_tokens=False)

    tokens = encode(timeline)
    if len(tokens) <= budget:
        return tokens
    if len(encode("")) >= budget:
        raise ValueError("Maximum length leaves no room for patient notes.")

    # shortcut: retain the latest text by character count, revisit if earlier notes prove important.
    low, high = 1, len(timeline) - 1
    best = None
    while low <= high:
        middle = (low + high) // 2
        tokens = encode(timeline[-middle:])
        if len(tokens) <= budget:
            best = tokens
            low = middle + 1
        else:
            high = middle - 1
    if best is None:
        raise ValueError("Maximum length leaves no room for patient notes.")
    return best


def training_row(tokenizer, prompt_tools, timeline, question, grade, max_length):
    prompt_ids = encode_prompt(tokenizer, prompt_tools, timeline, question, max_length)
    options = dict(zip(question.criteria, prompt_tools.aliases(tokenizer, list(question.criteria))))
    _, answer_id = options[grade]
    end_ids = tokenizer.encode(prompt_tools.IM_END, add_special_tokens=False)
    if len(end_ids) != 1:
        raise ValueError("D1 end-of-turn marker must be a single token.")
    completion = [answer_id, end_ids[0]]
    return {"input_ids": prompt_ids + completion, "labels": [-100] * len(prompt_ids) + completion}


def grade_probabilities(model, tokenizer, prompt_tools, question, prompt_ids):
    import torch

    device = model.get_input_embeddings().weight.device
    input_ids = torch.tensor([prompt_ids], device=device)
    with torch.inference_mode():
        logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        option_ids = {token_id for group in prompt_tools.readout_ids(tokenizer, question) for token_id in group}
        indices = sorted(option_ids)
        scores = dict(zip(indices, logits[indices].float().cpu().tolist()))
    return dict(zip(question.criteria, prompt_tools.readout(tokenizer, question, scores)))
