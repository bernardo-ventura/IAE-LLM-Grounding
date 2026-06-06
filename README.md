# Evaluating the Effect of Prompt Grounding on Consistency in Role-Play LLM Agents

Research project for the course **Artificial Intelligence for Entertainment (6 ECTS)**, University of Coimbra, 2025–2026.

We compare three prompt-engineering strategies — minimal time anchor (C1), persona grounding (C2), and strong grounding with explicit constraints and dialogue exemplars (C3) — for their effect on character hallucination in LLM role-play. The experiment uses a single model (`gemini-3.1-flash-lite`) role-playing four fictional characters (Harry Potter, Spider-Man, Luffy, Darth Vader) anchored at fixed points in their narrative timeline.

## Repository structure

```
.
├── experiment/                       # Reproducible pipeline
│   ├── conditions.json               # 12 system prompts (4 chars × 3 conditions)
│   ├── prompts.json                  # 20 prompts × 5 difficulty levels
│   ├── spatiotemporal_labels.json    # Per-character time anchors + should/should-not know
│   ├── run_experiment.py             # Generates 240 responses → results.csv
│   ├── judge.py                      # LLM-as-judge with CoT → annotations_auto.csv
│   ├── make_manual_template.py       # Stratified sample for manual validation
│   ├── analysis.ipynb                # Cohen's κ, McNemar, figures
│   ├── results.csv                   # 240 raw responses
│   ├── annotations_auto.csv          # 240 judge annotations
│   ├── annotations_manual.csv        # 48 manual annotations (validation)
│   └── results_*.png                 # Figures used in the report
│
├── report/                           # LaTeX source of the report
│   ├── report.tex
│   └── results_*.png
│
├── teacher-instructions.txt          # Course assignment brief
└── work-proposal.txt                 # Original 1-page topic proposal
```

## Reproducing the experiment

```bash
cd experiment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env                  # then paste your Gemini API key
.venv/bin/python run_experiment.py    # ~18 min, 240 calls
.venv/bin/python judge.py             # ~18 min, 240 calls
.venv/bin/python make_manual_template.py
# manually annotate annotations_manual_template.xlsx, save as annotations_manual.csv
.venv/bin/jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

Get a free Gemini API key at <https://aistudio.google.com/apikey>. The free tier (500 RPD) fits the full experiment in a single day.

## Key findings

- **Strong grounding (C3) is statistically superior** to both baseline and persona grounding (McNemar p < 0.0001).
- **Persona grounding alone (C2) does not improve over a time-anchored baseline (C1)** in the aggregate (p = 0.134) and can backfire substantially for characters with rich post-anchor canon (Spider-Man).
- **The C3 constraint generalises**: it refuses cross-universe references to universes not explicitly enumerated in the prompt (Lord of the Rings, Game of Thrones, Naruto), via a single abstract catch-all clause.

See [report/report.tex](report/report.tex) for the full discussion.

## AI disclosure

Code scaffolding, drafting of the prompt benchmark, and prose iteration on the report used Anthropic's Claude (via Claude Code). All experimental design choices, the running of experiments, the manual annotation, and the interpretation of results are the author's own.
