import re
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

FILES = {
    "zero_shot": "data/baseline_no_rag_predictions.csv",
    "few_shot": "data/few_shot_no_rag_predictions.csv",
    "rag": "data/rag_predictions.csv",
}

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

summary_rows = []

for run_name, path in FILES.items():
    df = pd.read_csv(path)
    judge_scores = []

    for _, row in df.iterrows():
        prompt = f"""Оцени ответ модели на вопрос.

Вопрос: {row['question']}
Эталонный ответ: {row['gold_answer']}
Ответ модели: {row['prediction']}

Поставь оценку от 0 до 5:
5 — ответ по смыслу полностью верный
4 — почти верный, но менее точный
3 — частично верный
2 — в основном неверный
1 — почти полностью неверный
0 — полностью неверный или не по вопросу

Верни только одно число от 0 до 5.
"""

        messages = [
            {"role": "system", "content": "Ты строгий судья, который оценивает только фактическую корректность ответа."},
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
            max_new_tokens=8,
            do_sample=False
        )

        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        match = re.search(r"[0-5]", response)
        score = int(match.group()) if match else 0
        judge_scores.append(score)

    df["judge_score"] = judge_scores
    df.to_csv(f"data/{run_name}_with_judge.csv", index=False, encoding="utf-8")

    summary_rows.append({
        "run": run_name,
        "judge_mean_score": sum(judge_scores) / len(judge_scores)
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("data/llm_judge_results.csv", index=False, encoding="utf-8")

print(summary_df)