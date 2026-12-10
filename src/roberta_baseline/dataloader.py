"""Dataset loading and multiple-choice tokenization for the RoBERTa-large baseline.

Nothing is downloaded at import time: call `load_tokenized_datasets()` explicitly.
"""
from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_CHECKPOINT = "roberta-large"
LABEL_MAP = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}


def _labels(examples, n):
    """Map answer letters to integer labels; unlabeled examples (e.g. test splits) get -100."""
    keys = examples.get("answerKey") or [None] * n
    return [LABEL_MAP.get(k, -100) if k else -100 for k in keys]


def _tokenize_choices(tokenizer, firsts, choices, num_choices):
    first_sentences, second_sentences = [], []
    for first, choice in zip(firsts, choices):
        texts = choice["text"]
        first_sentences.extend([first] * len(texts))
        second_sentences.extend(texts)

    tokenized = tokenizer(first_sentences, second_sentences, truncation=True)
    return {
        k: [v[i:i + num_choices] for i in range(0, len(v), num_choices)]
        for k, v in tokenized.items()
    }


def preprocess_csqa(examples, tokenizer):
    out = _tokenize_choices(tokenizer, examples["question"], examples["choices"], num_choices=5)
    out["label"] = _labels(examples, len(out["input_ids"]))
    return out


def preprocess_obqa(examples, tokenizer):
    # Prepend the supporting science fact to the question stem.
    firsts = [f"{fact} {q}" for fact, q in zip(examples["fact1"], examples["question_stem"])]
    out = _tokenize_choices(tokenizer, firsts, examples["choices"], num_choices=4)
    out["label"] = _labels(examples, len(out["input_ids"]))
    return out


def load_tokenized_datasets(model_checkpoint=MODEL_CHECKPOINT):
    """Download CSQA and OBQA, tokenize them, and return (tokenizer, tokenized_csqa, tokenized_obqa)."""
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

    csqa = load_dataset("commonsense_qa")
    obqa = load_dataset("openbookqa", "additional")

    tokenized_csqa = csqa.map(
        preprocess_csqa, batched=True, fn_kwargs={"tokenizer": tokenizer},
        remove_columns=csqa["train"].column_names,
    )
    tokenized_obqa = obqa.map(
        preprocess_obqa, batched=True, fn_kwargs={"tokenizer": tokenizer},
        remove_columns=obqa["train"].column_names,
    )
    return tokenizer, tokenized_csqa, tokenized_obqa
