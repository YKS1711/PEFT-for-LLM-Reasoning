"""Fine-tune RoBERTa-large for multiple-choice QA on CommonsenseQA and/or OpenBookQA.

Usage:
    python trainer.py                      # train on both datasets
    python trainer.py --datasets csqa      # one dataset only
"""
import argparse
from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch
from transformers import AutoModelForMultipleChoice, Trainer, TrainingArguments
from transformers.tokenization_utils_base import PaddingStrategy, PreTrainedTokenizerBase

from dataloader import MODEL_CHECKPOINT, load_tokenized_datasets

# Settings used for the results reported in the README.
EPOCHS = {"csqa": 4, "obqa": 10}


@dataclass
class DataCollatorForMultipleChoice:
    """Flattens (example, choice) pairs, pads them, and reshapes back to (batch, num_choices, seq_len)."""

    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features):
        labels = [feature.pop("label") for feature in features]
        batch_size = len(features)
        num_choices = len(features[0]["input_ids"])

        flattened = [
            {k: v[i] for k, v in feature.items()}
            for feature in features
            for i in range(num_choices)
        ]
        batch = self.tokenizer.pad(
            flattened,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        batch = {k: v.view(batch_size, num_choices, -1) for k, v in batch.items()}
        batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch


def compute_metrics(eval_predictions):
    predictions, labels = eval_predictions
    preds = np.argmax(predictions, axis=1)
    return {"accuracy": (preds == labels).astype(np.float32).mean().item()}


def train(name, dataset, tokenizer, output_root):
    model = AutoModelForMultipleChoice.from_pretrained(MODEL_CHECKPOINT)
    args = TrainingArguments(
        output_dir=f"{output_root}/{name}_model",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=EPOCHS[name],
        weight_decay=0.01,
        max_grad_norm=1.0,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorForMultipleChoice(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    metrics = trainer.evaluate()
    print(f"{name.upper()} validation accuracy: {metrics['eval_accuracy']:.4f}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=["csqa", "obqa"], default=["csqa", "obqa"])
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    tokenizer, tokenized_csqa, tokenized_obqa = load_tokenized_datasets()
    data = {"csqa": tokenized_csqa, "obqa": tokenized_obqa}
    for name in args.datasets:
        train(name, data[name], tokenizer, args.output_dir)


if __name__ == "__main__":
    main()
