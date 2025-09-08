from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model
from datasets import load_dataset, Dataset
from sklearn.model_selection import train_test_split
import os

# Set custom Hugging Face cache directory BEFORE any HF operations
# 1. Load the base model and tokenizer from HuggingFace
model_name = "swiss-ai/Apertus-8B-2509"  # or another open LLM
tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")

# 2. Prepare LoRA configuration and wrap the model 
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)

# 3. Load dataset (assuming it only has train split)
dataset = load_dataset("meta-math/MetaMathQA")
full_train_data = dataset["train"]

# Use a small subset for testing (set to None to use full dataset)
SUBSET_SIZE = 1000  # Change this to None or a larger number for full dataset
if SUBSET_SIZE is not None and len(full_train_data) > SUBSET_SIZE:
    print(f"Using subset of {SUBSET_SIZE} samples for testing")
    full_train_data = full_train_data.select(range(SUBSET_SIZE))

# Split the train data into train and test sets (80-20 split)
train_indices, test_indices = train_test_split(
    range(len(full_train_data)), 
    test_size=0.2, 
    random_state=42
)

# Create train and test datasets
train_data = full_train_data.select(train_indices)
test_data = full_train_data.select(test_indices)

print(f"Train samples: {len(train_data)}, Test samples: {len(test_data)}")

# Debug: Print dataset structure
print("Dataset columns:", full_train_data.column_names)
print("First example:", full_train_data[0])

# 4. Preprocess the data
def preprocess_function(examples):
    # Try different possible column names for MetaMathQA dataset
    if "query" in examples and "response" in examples:
        inputs = [q for q in examples["query"]]
        targets = [a for a in examples["response"]]
    elif "question" in examples and "answer" in examples:
        inputs = [q for q in examples["question"]]
        targets = [a for a in examples["answer"]]
    else:
        # Print available columns for debugging
        print("Available columns:", list(examples.keys()))
        raise KeyError("Could not find 'query'/'response' or 'question'/'answer' columns")
    
    # Format as prompt + answer
    texts = [f"Question: {q}\nAnswer: {a}" for q, a in zip(inputs, targets)]
    model_inputs = tokenizer(
        texts,
        max_length=512,
        truncation=True,
        padding="max_length",
    )
    model_inputs["labels"] = model_inputs["input_ids"].copy()
    return model_inputs

tokenized_train = train_data.map(preprocess_function, batched=True, remove_columns=train_data.column_names)
tokenized_test = test_data.map(preprocess_function, batched=True, remove_columns=test_data.column_names)

# 5. Set up training arguments
training_args = TrainingArguments(
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    num_train_epochs=1,
    learning_rate=2e-4,
    bf16=True,
    eval_strategy="steps",
    eval_steps=50,  # Reduced for small dataset
    save_steps=100,  # Reduced for small dataset
    output_dir="./output/apertus",
    logging_steps=5,  # More frequent logging for small dataset
    report_to="none"
)

# 6. Data collator
data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

# 7. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    data_collator=data_collator,
)

# 8. Finetune
trainer.train()
