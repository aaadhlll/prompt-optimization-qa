import json
from pathlib import Path
from datetime import datetime

import pandas as pd
from tqdm import tqdm

from .llm_client import call_model

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "test_questions.json"
PROMPT_V1_PATH = BASE_DIR / "prompts" / "system_v1.txt"
PROMPT_V2_PATH = BASE_DIR / "prompts" / "system_v2.txt"
RESULTS_DIR = BASE_DIR / "results"


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    system_v1 = load_text(PROMPT_V1_PATH)
    system_v2 = load_text(PROMPT_V2_PATH)

    records = []
    num_runs_per_prompt = 3

    for q in tqdm(questions, desc="Running experiments"):
        for run_id in range(1, num_runs_per_prompt + 1):
            for prompt_version, system_prompt in [("v1", system_v1), ("v2", system_v2)]:
                answer = call_model(
                    system_prompt=system_prompt,
                    user_message=q["question"],
                    temperature=0.9,
                )

                records.append({
                    "timestamp": datetime.utcnow().isoformat(),
                    "question_id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "expected_behavior": q["expected_behavior"],
                    "prompt_version": prompt_version,
                    "run_id": run_id,
                    "answer": answer,
                })

    df = pd.DataFrame(records)
    output_file = RESULTS_DIR / f"raw_results_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(output_file, index=False)
    print(f"Saved results to {output_file}")


if __name__ == "__main__":
    main()