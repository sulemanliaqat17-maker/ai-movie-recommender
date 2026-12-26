# AI Movie Recommender

<img src="assets/banner.svg" alt="AI Movie Recommender" width="100%">

[![checks](https://github.com/sulemanliaqat17-maker/ai-movie-recommender/actions/workflows/checks.yml/badge.svg)](https://github.com/sulemanliaqat17-maker/ai-movie-recommender/actions/workflows/checks.yml)

A recommender that combines six AI techniques, then explains in plain words why it picked each film. It can also settle on one film for two people with different tastes.

**[Try it live](https://suleman-movies.streamlit.app)**. If it is asleep, press the button and give it a minute to wake up.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

## How it works

```mermaid
flowchart LR
  A[Your preferences] --> B[Constraint filter] --> C[Weighted score] --> D[K-Means and neural network] --> E[Final ranking] --> F[Written reasons]
  B --> G[Search from a film you like]
  E --> H[Minimax for two people]
```

| Technique | What it does here | Code |
|---|---|---|
| Constraint satisfaction | Filters by genre, year, length and rating, and relaxes limits one at a time if nothing fits | [`csp_module.py`](modules/csp_module.py) |
| BFS, DFS and A* | Explores films linked by genre | [`search_module.py`](modules/search_module.py) |
| Weighted heuristic | Scores rating, votes, genre match and age | [`heuristic_module.py`](modules/heuristic_module.py) |
| K-Means and a neural network | Groups similar films and predicts ratings | [`ml_module.py`](modules/ml_module.py) |
| Minimax | Picks the film with the best worst case for two people | [`decision_module.py`](modules/decision_module.py) |
| Explanations | Writes the reason for each pick | [`explanation_module.py`](modules/explanation_module.py) |

## Tests

```bash
pytest -q
```

## Limits

- The 120 films in `data/movies.csv` are generated sample data, not real films. This shows how the techniques work together. It says nothing about real viewers.
- The neural network is trained and scored on the same small table, so its predicted ratings are a demonstration and not a measured result.

## Team

Muhammad Suleman and Muhammad Sumair.

---

Built by [Muhammad Suleman](https://github.com/sulemanliaqat17-maker). [Read the case study](https://muhammad-suleman-ai.vercel.app/projects/ai-movie-recommender).
