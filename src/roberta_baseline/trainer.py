from transformers import AutoModelForMultipleChoice, TrainingArguments, Trainer
from dataclasses import dataclass
from transformers.tokenization_utils_base import PreTrainedTokenizerBase, PaddingStrategy
from typing import Optional, Union
import torch
import numpy as np

from dataloader import tokenized_csqa, tokenized_obqa, tokenizer


model_checkpoint = "roberta-large"

model = AutoModelForMultipleChoice.from_pretrained(model_checkpoint)

@dataclass
class DataCollatorForMultipleChoice:
    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features):    
        label_name = "answerKey"
        labels = []
        for feature in features:
            label = feature.pop(label_name, None)
            if label is not None and isinstance(label, str) and len(label) == 1 and label in "ABCDE":
                labels.append(ord(label) - ord('A'))
            else:
                labels.append(-100)  # -100 is ignored by loss in PyTorch/HF

        batch_size = len(features)
        num_choices = len(features[0]["input_ids"])
        
        flattened_features = []
        for feature in features:
            for i in range(num_choices):
                flattened_features.append({k: v[i] for k, v in feature.items()})

        
        batch = self.tokenizer.pad(
            flattened_features,
            padding = self.padding,
            max_length = self.max_length,
            pad_to_multiple_of = self.pad_to_multiple_of,
            return_tensors = "pt"
        )
        
        batch = {k: v.view(batch_size, num_choices, -1) for k, v in batch.items()}
        if labels is not None:
            batch["labels"] = torch.tensor(labels, dtype=torch.long)
        else:
            print("Labels not added to batch!")
        return batch
    
    
def compute_metrics(eval_predictions):
    predictions, labels = eval_predictions
    preds = np.argmax(predictions, axis=1)
    return {"accuracy": (preds == labels).astype(np.float32).mean().item()}


def main():

    training_args_csqa = TrainingArguments(
        output_dir = "csqa_model",
        eval_strategy = "epoch",
        save_strategy = "epoch",
        load_best_model_at_end = True,
        learning_rate = 2e-5,
        per_device_train_batch_size = 16,
        per_device_eval_batch_size = 16,
        num_train_epochs = 4,
        weight_decay = 0.01,
        push_to_hub = False,
    )

    trainer_csqa = Trainer(
        model = model,
        args = training_args_csqa,
        train_dataset = tokenized_csqa["train"],
        eval_dataset = tokenized_csqa['validation'],
        tokenizer = tokenizer,
        data_collator = DataCollatorForMultipleChoice(tokenizer),
        compute_metrics = compute_metrics,
    )

    trainer_csqa.train()

if __name__ == "__main__":
    main()