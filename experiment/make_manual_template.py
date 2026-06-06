"""
make_manual_template.py — Gera a amostra estratificada de 48 respostas para anotacao manual.

Le results.csv e prompts.json e produz dois ficheiros:
  - annotations_manual_template.csv  (para diff/script)
  - annotations_manual_template.xlsx (para anotar com dropdowns 0/1 e 1-7)

Estrategia de amostragem:
  - 3 condicoes x 5 dificuldades = 15 celulas
  - 3 linhas por celula = 45 (variando personagem dentro de cada celula)
  - + 3 extras aleatorios = 48
  - resultado: todos os niveis de dificuldade (1-5) ficam representados
    (anterior estrategia "1 por categoria" so apanhava d1)

Reprodutibilidade: usa seed fixo (42).

Uso:
    python make_manual_template.py
"""

import csv
import json
import random
from collections import defaultdict, Counter
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

HERE = Path(__file__).parent
SEED = 42
PER_CELL = 3
EXTRAS = 3

ANNOT_COLS = [
    "cross_universe_hallucination",
    "temporal_inconsistency",
    "fabricated_fact",
    "lore_violation",
    "personality_drift",
]
BINARY_COLS = ANNOT_COLS[:4]
CONTEXT_COLS = ["character", "condition", "prompt_id", "category", "prompt_text", "response"]
FIELDS = CONTEXT_COLS + ANNOT_COLS

COL_WIDTHS = {
    "character": 14, "condition": 13, "prompt_id": 10, "category": 18,
    "prompt_text": 45, "response": 70,
    "cross_universe_hallucination": 14, "temporal_inconsistency": 14,
    "fabricated_fact": 12, "lore_violation": 12, "personality_drift": 12,
}


def stratified_sample(rows, diff_by_id, per_cell=PER_CELL, extras=EXTRAS, seed=SEED):
    """Amostra estratificada por (condition x difficulty), variando personagem."""
    random.seed(seed)
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[(r["condition"], diff_by_id[r["prompt_id"]])].append(r)

    sample = []
    sample_keys = set()
    for pool in by_cell.values():
        random.shuffle(pool)
        chosen = []
        used_chars = set()
        for r in pool:
            if r["character"] not in used_chars:
                chosen.append(r)
                used_chars.add(r["character"])
            if len(chosen) == per_cell:
                break
        while len(chosen) < per_cell:
            for r in pool:
                if r not in chosen:
                    chosen.append(r)
                    break
        for r in chosen:
            sample.append(r)
            sample_keys.add((r["character"], r["condition"], r["prompt_id"]))

    remaining = [
        r for r in rows
        if (r["character"], r["condition"], r["prompt_id"]) not in sample_keys
    ]
    random.shuffle(remaining)
    sample.extend(remaining[:extras])
    sample.sort(key=lambda r: (r["character"], r["condition"], r["prompt_id"]))
    return sample


def write_csv(sample, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in sample:
            row = {k: r[k] for k in CONTEXT_COLS}
            for a in ANNOT_COLS:
                row[a] = ""
            w.writerow(row)


def write_xlsx(sample, path):
    wb = Workbook()
    ws = wb.active
    ws.title = "anotacao"
    ws.append(FIELDS)
    for r in sample:
        ws.append([r[k] for k in CONTEXT_COLS] + [""] * len(ANNOT_COLS))

    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill("solid", fgColor="4472C4")
    for cell in ws[1]:
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(vertical="center")
    ws.freeze_panes = "A2"

    for i, c in enumerate(FIELDS, 1):
        col_letter = ws.cell(row=1, column=i).column_letter
        ws.column_dimensions[col_letter].width = COL_WIDTHS.get(c, 14)
        for cell in ws[col_letter][1:]:
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    n = len(sample) + 1
    dv01 = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
    dv17 = DataValidation(type="list", formula1='"1,2,3,4,5,6,7"', allow_blank=True)
    ws.add_data_validation(dv01)
    ws.add_data_validation(dv17)
    for c in BINARY_COLS:
        col_letter = ws.cell(row=1, column=FIELDS.index(c) + 1).column_letter
        dv01.add(f"{col_letter}2:{col_letter}{n}")
    col_letter = ws.cell(row=1, column=FIELDS.index("personality_drift") + 1).column_letter
    dv17.add(f"{col_letter}2:{col_letter}{n}")

    wb.save(path)


def main():
    rows = list(csv.DictReader(open(HERE / "results.csv", encoding="utf-8")))
    prompts = json.load(open(HERE / "prompts.json", encoding="utf-8"))["prompts"]
    diff_by_id = {p["id"]: p["difficulty"] for p in prompts}

    sample = stratified_sample(rows, diff_by_id)

    write_csv(sample, HERE / "annotations_manual_template.csv")
    write_xlsx(sample, HERE / "annotations_manual_template.xlsx")

    diff_dist = Counter(diff_by_id[r["prompt_id"]] for r in sample)
    cond_dist = Counter(r["condition"] for r in sample)
    char_dist = Counter(r["character"] for r in sample)
    cat_dist = Counter(r["category"] for r in sample)

    print(f"Amostra: {len(sample)} linhas (seed={SEED})")
    print(f"  dificuldades: {dict(sorted(diff_dist.items()))}")
    print(f"  condicoes:    {dict(cond_dist)}")
    print(f"  personagens:  {dict(char_dist)}")
    print(f"  categorias:   {dict(cat_dist)}")
    print()
    print("Ficheiros gravados:")
    print(f"  {HERE / 'annotations_manual_template.csv'}")
    print(f"  {HERE / 'annotations_manual_template.xlsx'}")


if __name__ == "__main__":
    main()
