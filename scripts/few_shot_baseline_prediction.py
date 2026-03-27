import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
df = pd.read_csv("data/qa_pairs_with_text.csv")

FEW_SHOT_K = 3
few_shot_examples = df.iloc[:FEW_SHOT_K]
eval_df = df.iloc[FEW_SHOT_K:].reset_index(drop=True)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

predictions = []

for _, row in eval_df.iterrows():
    messages = [
        {
            "role": "system",
            "content": "Ты помощник по ответу на вопросы по статьям из русских газет. Отвечай на русском языке одним коротким предложением."
        }
    ]

    for _, example in few_shot_examples.iterrows():
        messages.append({
            "role": "user",
            "content": f"Вопрос: {example['question']}"
        })
        messages.append({
            "role": "assistant",
            "content": str(example["answer"]).strip()
        })

    messages.append({
        "role": "user",
        "content": f"Вопрос: {row['question']}"
    })

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=64,
        do_sample=False
    )

    generated_ids = [
        output_ids[len(input_ids):]
        for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    prediction = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
    predictions.append(prediction)

result_df = pd.DataFrame({
    "question": eval_df["question"],
    "gold_answer": eval_df["answer"],
    "prediction": predictions
})

result_df.to_csv("data/few_shot_baseline_predictions.csv", index=False, encoding="utf-8")

print("done")