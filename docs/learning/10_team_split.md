# 10 Team split

Each member owns one area and can explain it in depth, and knows the other two well enough to answer a basic
question. Examiners often ask a member about someone else's area to check the whole team understands the project.

## Who owns what

| | Member 1: problem, data, business | Member 2: the search | Member 3: system and evaluation |
|---|---|---|---|
| Story | why search failure costs money; what the data is | how a query becomes results | how it runs, and how we know it works |
| Guides | 01, 02, 07 Parts 4 and 5 | 03, 04, 05 | 06, 07 Parts 1 to 3, 09 |
| Notebook phases | 1 to 3, 17 | 4 to 11 | 12 to 16 |
| Viva questions (08) | Q6 to Q24 | Q25 to Q50 | Q51 to Q66 |
| Dashboard pages | Overview, Money, Missed searches | Try it | Quality, Under the hood |
| Code to be able to open and point at | `data/prepare_catalog.py`, `data/generate_search_logs.py`, `evaluation/business.py` | `app/search_engine.py`, `app/train_intent.py` | `app/main.py`, `docker/docker-compose.yml`, `evaluation/run_evaluation.py`, `evaluation/oracle.py` |
| Demo role | opens and closes; the Money page | the live searches | drives the screen; Quality and Grafana |

**Everyone** must know guide 01 (the big picture), guide 05 (one query end to end), the eight numbers below, and
Q1 to Q5 and Q67 to Q73.

## The eight numbers everyone must know

| Number | What |
|---|---|
| 16.2% | searches ending empty with the old search (simulated log) |
| 54% | of empty searches caused by spelling |
| 0.55 to 0.86 | nDCG@10, old to new, on 327 test queries |
| 24.5% to 1.1% | empty pages for products the shop sells |
| 80% | unsold products answered "not sold here" |
| 28.8 ms | 95 of 100 searches answered within, in Docker (target 30) |
| 9.6% to 11.97% | conversion, simulated |
| 0.056 points | the conversion rise that pays for a year of costs (Base case) |

## One-week study plan

| Day | Everyone | Own area |
|---|---|---|
| 1 | Read 01 and 05. Run the notebook top to bottom | Read your guides once, quickly |
| 2 | Try 15 queries in the dashboard, including your own | Read your guides again with the notebook open next to them |
| 3 | | Answer your viva questions out loud, then check the model answers. Mark the ones you got wrong |
| 4 | Swap: each member explains their area to the other two in 10 minutes, then takes questions | Fix the gaps from day 3 |
| 5 | Read the other two members' viva questions and answer them out loud | Open your code files and find where each step happens |
| 6 | Full rehearsal: 5-minute demo (guide 09), then 20 minutes of mixed questions, each member asking the others | |
| 7 | Second rehearsal with the fallback: run the demo from the notebook as if the dashboard were down. Rest | |

## Rules for the viva

1. Answer the question asked, with one number, then stop.
2. If a question is about another member's area, answer briefly, then say "[name] built that part and can go deeper".
   It shows teamwork, not weakness.
3. If you don't know, say so and say how you'd find out. Never guess a number.
4. State limitations before the examiner does: simulated shoppers, AI-graded labels, no live A/B test.
5. Use "we", not "the AI". The team made the decisions; the AI disclosure in the final report covers what the AI
   helped with.
