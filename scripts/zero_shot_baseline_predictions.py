import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "Qwen/Qwen2.5-1.5B-Instruct"
df = pd.read_csv("data/qa_pairs_with_text.csv")

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

predictions = []

for _, row in df.iterrows():
    prompt = (
        "Вот тебе вопрос по одной из статей российских СМИ. "
        "Ответь на русском языке одним коротким предложением. "
        f"Вопрос: {row['question']}"
    )

    messages = [
        {"role": "system", "content": "Ты помощник по ответу на вопросы по статьям из русских газет."},
        {"role": "user", "content": prompt}
    ]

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
    "question": df["question"],
    "gold_answer": df["answer"],
    "prediction": predictions
})

result_df.to_csv("data/zero_shot_baseline_predictions.csv", index=False, encoding="utf-8")

print("done")