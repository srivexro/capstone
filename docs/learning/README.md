# Learning pack

Study material for the three team members. It explains the whole project in plain language, so each of you can
present your own area in the viva and answer questions about the rest.

Each guide covers one topic, with a picture or table for each idea and no technical term left unexplained.
Numbers come from the project's own outputs (`outputs/`), so they match the reports and the dashboard.

| Guide | What it covers | Who must know it well |
|---|---|---|
| [01 The big picture](01_big_picture.md) | The problem in money terms, the measures, the system in one picture, a glossary | everyone |
| [02 Data](02_data.md) | The Amazon catalog, how it was cleaned, why the logs are simulated and how | Member 1 |
| [03 Understanding the query](03_understanding_the_query.md) | Cleaning the query, spelling correction, the kind of search, filters | Member 2 |
| [04 Finding and ranking](04_finding_and_ranking.md) | Embeddings, Qdrant, keyword search, the relevance gate, recovery, ranking | Member 2 |
| [05 One query, end to end](05_one_query_end_to_end.md) | One real query followed through every step, with the actual values | everyone |
| [06 The system](06_system.md) | API, Docker, Prometheus and Grafana, Streamlit | Member 3 |
| [07 Evaluation and business case](07_evaluation_and_business.md) | Each measure in one sentence, the ablation, the click model, the ROI by hand | Members 1 and 3 |
| [08 Viva questions](08_viva_questions.md) | 73 likely questions with model answers, by owner, plus tricky ones | everyone |
| [09 Demo script](09_demo_script.md) | A 5-minute live demo with a fallback plan | Member 3 leads |
| [10 Team split](10_team_split.md) | Who owns what, and a one-week study plan | everyone |

**How to use it.** Read 01 and 05 first, whatever your area. Then read your own guides twice: once to understand,
once with the notebook open next to it. Finish with the questions in 08, answering out loud before reading the model
answer.
