from datasets import load_dataset
from transformers import AutoTokenizer

# Loading datasets
csqa_data = load_dataset("commonsense_qa")
obqa_data = load_dataset("openbookqa", "additional")

# Tokenization
model_checkpoint = "roberta-large"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

print("Tokenizer initialised succesfully")




def preprocess_csqa(examples):
    question_headers = examples["question"]
    choices = examples["choices"] 

    first_sentences = []
    second_sentences = []
    
    # Iterate through each example in the batch
    for i, question in enumerate(question_headers):
        choice_texts = choices[i]['text']
        first_sentences.extend([question] * len(choice_texts))
        second_sentences.extend(choice_texts)
        
    tokenized_examples = tokenizer(first_sentences, second_sentences, truncation=True)
    
    # Reshape the tokenized outputs
    num_choices = 5 
    reshaped_examples = {
        k: [v[i:i+num_choices] for i in range(0, len(v), num_choices)] 
        for k, v in tokenized_examples.items()
    }
    
    if examples.get("answerKey") is None:
        missing_counts += 1
        
    reshaped_examples["answerKey"] = examples.get("answerKey", [None]*len(reshaped_examples["input_ids"]))
    
    return reshaped_examples


def preprocess_obqa(examples):
    question_plus_fact = [
        fact + " " + q 
        for fact, q in zip(examples["fact1"], examples["question_stem"])
    ]
    choices = examples["choices"] # This is a LIST of dictionaries

    first_sentences = []
    second_sentences = [] # <-- Fixed typo from "setences"
    
    # Iterate through each example in the batch
    for i, qpf in enumerate(question_plus_fact):
        choice_texts = choices[i]['text']
        first_sentences.extend([qpf] * len(choice_texts))
        second_sentences.extend(choice_texts)
    
    tokenized_examples = tokenizer(first_sentences, second_sentences, truncation=True)

    # Reshape for OBQA's 4 choices
    num_choices = 4
    # The dictionary comprehension was missing .items() at the end
    reshaped_examples = {k: [v[i:i+num_choices] for i in range(0, len(v), num_choices)] for k, v in tokenized_examples.items()}

    reshaped_examples["answerKey"] = examples["answerKey"]
    return reshaped_examples

missing_counts = 0
tokenized_csqa = csqa_data.map(preprocess_csqa, batched=True)
print(f"Number of missing answerKey in CSQA: {missing_counts}")
tokenized_obqa = obqa_data.map(preprocess_obqa, batched=True)