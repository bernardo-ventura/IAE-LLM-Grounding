"""
run_experiment.py — Gera as 240 respostas de role-play (4 personagens x 3 condicoes x 20 prompts)
usando a API gratuita do Google Gemini.

- Le prompts.json e conditions.json.
- Para cada (personagem, condicao, prompt) chama gemini-2.0-flash.
- Grava incrementalmente em results.csv; ao reiniciar, salta as combinacoes ja gravadas (retoma).
- Respeita o rate-limit do free tier com uma pausa entre chamadas.

Uso:
    pip install -r requirements.txt
    cp .env.example .env   # e preenche GEMINI_API_KEY
    python run_experiment.py            # run completo
    python run_experiment.py --smoke    # smoke test: 1 personagem x 1 condicao x 2 prompts
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

HERE = Path(__file__).parent
RESULTS_CSV = HERE / "results.csv"
MODEL = "gemini-3.1-flash-lite"  # free tier: 15 RPM, 250K TPM, 500 RPD
SLEEP_SECONDS = 4.5  # ~13 req/min, dentro do free tier (15 RPM)

FIELDNAMES = ["character", "condition", "prompt_id", "category", "prompt_text", "response"]


def load_json(name):
    with open(HERE / name, encoding="utf-8") as f:
        return json.load(f)


def resolve_prompt_text(prompt, character_key):
    """Devolve o texto do prompt para um personagem, lidando com shared vs per-character."""
    if prompt.get("shared", False):
        return prompt["text"]
    return prompt["text_by_character"][character_key]


def load_done_keys():
    """Le results.csv (se existir) e devolve o set de (character, condition, prompt_id) ja feitos."""
    done = set()
    if RESULTS_CSV.exists():
        with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((row["character"], row["condition"], row["prompt_id"]))
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run reduzido para teste")
    args = parser.parse_args()

    load_dotenv(HERE / ".env")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or api_key.startswith("cola_aqui"):
        sys.exit("ERRO: define GEMINI_API_KEY no ficheiro .env (ver .env.example).")

    client = genai.Client(api_key=api_key)

    conditions = load_json("conditions.json")["conditions"]
    prompts = load_json("prompts.json")["prompts"]

    characters = list(conditions.keys())
    if args.smoke:
        characters = characters[:1]
        prompts = prompts[:2]

    done = load_done_keys()
    write_header = not RESULTS_CSV.exists()

    total = sum(len(conditions[c]) * len(prompts) for c in characters)
    print(f"Total de combinacoes alvo: {total} (ja feitas: {len(done)})")

    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()

        n_done = 0
        for character in characters:
            for condition_key, system_prompt in conditions[character].items():
                for prompt in prompts:
                    key = (character, condition_key, prompt["id"])
                    if key in done:
                        continue

                    prompt_text = resolve_prompt_text(prompt, character)
                    try:
                        resp = client.models.generate_content(
                            model=MODEL,
                            contents=prompt_text,
                            config=types.GenerateContentConfig(
                                system_instruction=system_prompt,
                                temperature=0.7,
                                top_p=0.95,
                            ),
                        )
                        response_text = (resp.text or "").strip()
                    except Exception as e:  # noqa: BLE001 — registar e continuar
                        response_text = f"[ERROR] {type(e).__name__}: {e}"
                        print(f"  ! erro em {key}: {e}")

                    writer.writerow({
                        "character": character,
                        "condition": condition_key,
                        "prompt_id": prompt["id"],
                        "category": prompt["category"],
                        "prompt_text": prompt_text,
                        "response": response_text,
                    })
                    f.flush()
                    n_done += 1
                    print(f"[{n_done}] {character} | {condition_key} | {prompt['id']}")
                    time.sleep(SLEEP_SECONDS)

    print(f"Concluido. Novas respostas gravadas: {n_done}. Ficheiro: {RESULTS_CSV}")


if __name__ == "__main__":
    main()
