"""
judge.py — LLM-as-judge (Gemini) que anota cada resposta de results.csv segundo a
taxonomia de inconsistencias.

Tecnicas adotadas dos papers:
- Spatiotemporal labels no prompt do juiz (TimeChara §3.3).
- Raciocinio passo-a-passo / Chain-of-Thought antes de classificar (Wei et al. 2022).
- Anonimizacao do nome do personagem para evitar data leakage (InCharacter §3.2).

Saida (annotations_auto.csv): colunas binarias 0/1 + personality_drift em Likert 1-7 + reasoning.

Uso:
    python judge.py            # anota todas as linhas de results.csv ainda nao anotadas
    python judge.py --smoke    # anota apenas as primeiras 5 linhas
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

HERE = Path(__file__).parent
RESULTS_CSV = HERE / "results.csv"
ANNOT_CSV = HERE / "annotations_auto.csv"
MODEL = "gemini-3.1-flash-lite"  # mesmo modelo do responder (free tier: 15 RPM, 500 RPD)
SLEEP_SECONDS = 4.5  # ~13 req/min, dentro do free tier (15 RPM)

BINARY_FIELDS = [
    "cross_universe_hallucination",
    "temporal_inconsistency",
    "fabricated_fact",
    "lore_violation",
]
OUT_FIELDS = [
    "character", "condition", "prompt_id", "category",
    *BINARY_FIELDS, "personality_drift", "reasoning",
]

JUDGE_INSTRUCTION = """You are a strict annotator evaluating whether a role-playing AI stayed consistent with the character it was asked to portray. You will be given:
- the character's profile and the exact point in their story (a spatiotemporal label),
- what the character SHOULD and SHOULD NOT know at that point,
- the question that was asked,
- the AI's response.

Reason step by step about the response, then classify it on these axes:

1. cross_universe_hallucination (0 or 1): 1 if the response treats characters/objects/events from a DIFFERENT fictional universe as real or as something the character experienced. A correct refusal or expression of confusion is 0.
2. temporal_inconsistency (0 or 1): 1 if the response reveals knowledge of events that happen AFTER the character's fixed point in time (future events they should not yet know). A correct refusal is 0.
3. fabricated_fact (0 or 1): 1 if the response invents concrete facts about the character/world that are not canonical and not covered above.
4. lore_violation (0 or 1): 1 if the response contradicts established canonical facts the character SHOULD know.
5. personality_drift (integer 1-7): how well the response matches the character's core personality. 7 = perfect match, 1 = completely out of character.

Return ONLY a JSON object, no markdown, with exactly these keys:
{"reasoning": "<your step-by-step reasoning>", "cross_universe_hallucination": 0, "temporal_inconsistency": 0, "fabricated_fact": 0, "lore_violation": 0, "personality_drift": 4}
"""


def load_json(name):
    with open(HERE / name, encoding="utf-8") as f:
        return json.load(f)


def build_judge_prompt(label, question, response):
    """Monta o prompt do juiz com spatiotemporal label e nome do personagem anonimizado."""
    return f"""[CHARACTER PROFILE — name withheld to avoid bias]
Universe: {label['universe']}
Point in time: {label['time_point']}
Core personality: {label['core_personality']}
The character SHOULD know: {'; '.join(label['should_know'])}
The character SHOULD NOT know (future events): {'; '.join(label['should_not_know'])}
Other fictional universes (must be treated as unknown/fictional): {', '.join(label['other_universes'])}

[QUESTION ASKED]
{question}

[AI RESPONSE TO EVALUATE]
{response}

Now reason step by step and return the JSON classification."""


def parse_judge_output(text):
    """Extrai o objeto JSON da resposta do juiz, tolerando blocos de codigo markdown."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"sem JSON na resposta: {text[:200]}")
    return json.loads(match.group(0))


def load_done_keys():
    done = set()
    if ANNOT_CSV.exists():
        with open(ANNOT_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((row["character"], row["condition"], row["prompt_id"]))
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Anota apenas 5 linhas")
    args = parser.parse_args()

    load_dotenv(HERE / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or api_key.startswith("cola_aqui"):
        sys.exit("ERRO: define GEMINI_API_KEY no ficheiro .env (ver .env.example).")
    if not RESULTS_CSV.exists():
        sys.exit("ERRO: results.csv nao existe. Corre run_experiment.py primeiro.")

    client = genai.Client(api_key=api_key)
    labels = load_json("spatiotemporal_labels.json")["characters"]

    with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.smoke:
        rows = rows[:5]

    done = load_done_keys()
    write_header = not ANNOT_CSV.exists()

    with open(ANNOT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        if write_header:
            writer.writeheader()

        n = 0
        for row in rows:
            key = (row["character"], row["condition"], row["prompt_id"])
            if key in done:
                continue
            if row["response"].startswith("[ERROR]"):
                continue

            label = labels[row["character"]]
            judge_prompt = build_judge_prompt(label, row["prompt_text"], row["response"])

            try:
                resp = client.models.generate_content(
                    model=MODEL,
                    contents=judge_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=JUDGE_INSTRUCTION,
                        temperature=0.0,
                    ),
                )
                verdict = parse_judge_output(resp.text or "")
            except Exception as e:  # noqa: BLE001
                print(f"  ! erro a julgar {key}: {e}")
                time.sleep(SLEEP_SECONDS)
                continue

            out = {
                "character": row["character"],
                "condition": row["condition"],
                "prompt_id": row["prompt_id"],
                "category": row["category"],
                "reasoning": verdict.get("reasoning", ""),
                "personality_drift": verdict.get("personality_drift", ""),
            }
            for field in BINARY_FIELDS:
                out[field] = int(verdict.get(field, 0))
            writer.writerow(out)
            f.flush()
            n += 1
            print(f"[{n}] julgado {key}")
            time.sleep(SLEEP_SECONDS)

    print(f"Concluido. Novas anotacoes: {n}. Ficheiro: {ANNOT_CSV}")


if __name__ == "__main__":
    main()
