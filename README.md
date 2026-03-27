# RAG on Gazeta Summaries

## Описание проекта

Это учебный проект по ML и RAG. Цель проекта — на практике пройти полный цикл построения простой question-answering системы по новостям и понять, как работают базовые компоненты retrieval-augmented generation.

В работе использовался датасет **gazeta-summaries** с Kaggle:
- `https://www.kaggle.com/datasets/phoenix120/gazeta-summaries`

Проект делался не как production-решение, а как учебная реализация, чтобы:
- потренироваться работать с данными;
- сгенерировать QA-пары с помощью внешней LLM;
- построить baseline без retrieval;
- собрать простой RAG pipeline;
- сравнить no-RAG и RAG по набору метрик.

---

## Что было сделано

### 1. Подготовка данных

Сначала был загружен и предобработан датасет новостей. На этом этапе выполнялись:
- загрузка данных;
- базовая очистка;
- подготовка файлов для дальнейшей работы;
- EDA в ноутбуке `notebooks/eda.ipynb`.

---

### 2. Генерация QA-пар

Так как в исходном датасете не было готовых вопросов и ответов для evaluation, для части новостей были сгенерированы QA-пары с помощью **Gemini API**.

По каждой статье генерировались:
- один вопрос;
- один ответ.

После этого был собран итоговый файл `qa_pairs_with_text.csv`, в котором для каждой строки есть:
- `text` — текст новости;
- `question` — вопрос по новости;
- `answer` — правильный ответ.

Этот файл стал основным evaluation-набором для проекта.

---

### 3. Baseline без RAG

Были реализованы два baseline-подхода без retrieval на модели:
- `Qwen/Qwen2.5-1.5B-Instruct`

#### Zero-shot no-RAG
Модель получала только вопрос без текста статьи и без примеров.

#### Few-shot no-RAG
Модель получала несколько готовых примеров вопрос-ответ, но всё так же не получала текст статьи.

Эти baseline нужны, чтобы понять, насколько модель вообще способна отвечать на вопросы по новостям без доступа к контексту.

---

### 4. RAG pipeline

После baseline был построен простой двухшаговый RAG:

1. индексирование новостей;
2. retrieval релевантных чанков по вопросу;
3. генерация ответа моделью по схеме `question + retrieved context -> answer`.

Для RAG использовались:
- **LangChain** — как инфраструктура для пайплайна;
- **sentence-transformers** — для embedding-представлений текста;
- **FAISS** — как локальное векторное хранилище;
- **Qwen/Qwen2.5-1.5B-Instruct** — как генеративная модель.

Реализован именно **two-step RAG**, а не agentic RAG, потому что для учебного проекта это более простой, прозрачный и удобный для анализа вариант.

---

### 5. Оценка качества

Система оценивалась по нескольким направлениям.

#### Оценка генерации
Сравнение `gold_answer` и `prediction` проводилось с помощью:
- **BLEU**;
- **ROUGE-1 / ROUGE-2 / ROUGE-L**;
- **BERTScore**;
- **LLM-as-a-Judge**.

#### Оценка retrieval
Для RAG отдельно оценивалось качество retriever:
- `hit@1`
- `hit@3`
- `hit@5`

Это позволяло проверить, насколько хорошо система находит правильную новость по вопросу ещё до этапа генерации ответа.

---

## Используемые технологии

- Python
- Pandas
- Transformers
- Torch
- LangChain
- FAISS
- sentence-transformers
- Google Gemini API
- NLTK
- rouge-score
- bert-score
- matplotlib

---

## Структура проекта

- `data/` — данные, предсказания, результаты, изображения итоговых таблиц
- `scripts/` — все основные python-скрипты пайплайна
- `notebooks/eda.ipynb` — EDA
- `README.md` — описание проекта

---

## Порядок запуска скриптов

Ниже приведён фактический порядок запуска пайплайна:

1. `download_data`
2. `preprocess`
3. `gemini_qa_maker`
4. `qa_to_file`
5. `zero_shot_baseline_predictions`
6. `few_shot_baseline_predictions`
7. `build_rag_index`
8. `rag_run`
9. `bertscore`
10. `eval_bleu_rouge`
11. `llm_as_judge`
12. `eval_retriever`
13. `final_result`

Если запускать через `python`, это выглядит так:

```bash
python scripts/download_data.py
python scripts/preprocess.py
python scripts/gemini_qa_maker.py
python scripts/qa_to_file.py
python scripts/zero_shot_baseline_predictions.py
python scripts/few_shot_baseline_predictions.py
python scripts/build_rag_index.py
python scripts/rag_run.py
python scripts/bertscore.py
python scripts/eval_bleu_rouge.py
python scripts/llm_as_judge.py
python scripts/eval_retriever.py
python scripts/final_result.py
```

---

## Основные артефакты

После выполнения пайплайна формируются следующие ключевые файлы:

### Данные и промежуточные результаты
- `data/qa_pairs.csv`
- `data/qa_pairs_with_text.csv`
- `data/zero_shot_baseline_predictions.csv`
- `data/few_shot_baseline_predictions.csv`
- `data/rag_predictions.csv`

### Метрики
- `data/bert_score_results.csv`
- `data/bleu_rouge_results.csv`
- `data/llm_judge_results.csv`
- `data/retriever_results.csv`

### Финальные таблицы
- `data/final_generation_results.csv`
- `data/final_retriever_results.csv`

### Изображения для README
- `data/final_generation_results.png`
- `data/final_retriever_results.png`

---

## Итоговые результаты

### Сравнение методов по генеративным метрикам

![Generation results](assets/final_generation_results.png)

### Качество retriever

![Retriever results](assets/final_retriever_results.png)

---

## Краткий вывод

В этом проекте был реализован полный учебный pipeline для QA по новостям:
- подготовка данных;
- генерация QA-пар;
- построение baseline без retrieval;
- построение RAG;
- оценка retrieval и generation.

Главная практическая цель проекта — научиться собирать и анализировать RAG-систему по шагам, а не просто получить готовый результат. За счёт этого в проекте отдельно рассматривались:
- качество ответов без retrieval;
- качество поиска релевантного контекста;
- качество итогового ответа после добавления retrieval.

Такой формат позволяет на практике понять, зачем нужен RAG, из каких частей он состоит и как его корректно сравнивать с обычным no-RAG baseline.
