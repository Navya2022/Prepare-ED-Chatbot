from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Trainer, TrainingArguments, pipeline
from datasets import Dataset
import json
from flask import Flask, request, Response,jsonify
from flask_cors import CORS

# Load dataset
with open("fire_qa_500_input_output.json", 'r') as f:
    data = json.load(f)

dataset = Dataset.from_list(data)

model_name = "./fire_chatbot"
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

# Preprocess
def preprocess(example):
    tokenized_input = tokenizer(
        example["input"],
        truncation=True,
        padding="max_length",
        max_length=128
    )
    tokenized_output = tokenizer(
        example["output"],
        truncation=True,
        padding="max_length",
        max_length=128
    )
    tokenized_input["labels"] = tokenized_output["input_ids"]
    return tokenized_input

tokenized_dataset = dataset.map(preprocess, remove_columns=["input", "output"])

# Training
training_args = TrainingArguments(
    output_dir="./fire_chatbot",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    save_steps=500,
    save_total_limit=2,
    logging_dir="./logs"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    
)

#trainer.train()

# Save fine-tuned model
model.save_pretrained("./fire_chatbot")
tokenizer.save_pretrained("./fire_chatbot")


app = Flask(__name__)
CORS(app)

chatbot = pipeline("text2text-generation", model_name)  # load once

@app.route("/health", methods=["GET"])
def health():
    print("here")
    return jsonify({
        "status": "ok",
        "message": "Server is running",
        "model_loaded": True 
    })

@app.route("/text", methods=["POST"])
def connect():
    # Read raw plain text
    message = request.data.decode("utf-8")

    response = chatbot(message, max_length=128, repetition_penalty=3.0)[0]["generated_text"]

    return Response(response, mimetype="text/plain")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5002)
# Inference using the fine-tuned T5
chatbot = pipeline("text2text-generation", model=model, tokenizer=tokenizer)
'''
chatbot = pipeline("text2text-generation", model_name)  # load once
while True:
    user_input = input("You: ")
    response = chatbot(user_input, max_length=128, repetition_penalty=5.0)[0]["generated_text"]
    print("Bot:", response)
'''