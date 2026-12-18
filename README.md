# Assignment 1 — Contextual and Non-Stationary Multi-Armed Bandits

**Course:** GOOP 3210 — Reinforcement Learning for Big Data  
**Student ID / seed:** 242462

## Contents
- `Assignment_1.ipynb` — executable notebook implementing all required tasks.
- `synthetic_dataset.csv` — evaluator-side synthetic log for sudden-shift run 0, including contexts, per-arm probabilities and potential outcomes.
- `Assignment_1_Report.pdf` — experimental report with methodology, tables, visualizations and conclusions.
- `results_assignment1/` — CSV result tables and generated figures.
- `DEFENCE_NOTES.md` — short defence guide.

## Run
Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
jupyter notebook Assignment_1.ipynb
```

Run all cells from top to bottom. The notebook generates the individual configuration from seed `242462`, then runs 20,000 interactions per run, five runs per environment, and the nine sensitivity settings. Results are written to `results_assignment1/`.

## Experimental design
The same environment trajectory (contexts, parameter path and potential outcomes) is shared by all algorithms within each run. Each agent has an independent random stream and receives only the current context and the selected arm's reward. Potential outcomes are retained by the simulator for offline expected-regret evaluation only.

## GitHub
To publish this repository, create an empty GitHub repository and run:

```bash
git init
git add .
git commit -m "Complete contextual bandits assignment 1"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```
