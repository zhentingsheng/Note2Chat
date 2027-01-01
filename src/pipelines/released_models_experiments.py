"""Evaluate the released Note2Chat-ST and Note2Chat-MT models on the test set.

The adapters are read from adapters/ if present, otherwise downloaded from
Hugging Face. Set NOTE2CHAT_ST / NOTE2CHAT_MT to use another path or repo ID.
"""
import os
from typing import List

from pipelines.experiment_tools import Experiment, MODELS, run_experiments


def adapter(name: str) -> str:
    override = os.getenv(name.upper().replace("-", "_"))
    if override:
        return override
    local_path = f"adapters/{name}"
    return local_path if os.path.isdir(local_path) else f"youngzhou12/{name}"


# max_turn is the dialogue length (in messages) at which the doctor must give its
# diagnoses. These are the values used for the results in the paper.
RELEASED_EXPERIMENTS: List[Experiment] = [
    Experiment(
        name="Note2Chat-ST",
        model_path=f"{MODELS}/Qwen2.5-7B-Instruct",
        lora_path=adapter("Note2Chat-ST"),
        turn_mode="single",
        max_turn=26,
    ),
    Experiment(
        name="Note2Chat-MT",
        model_path=f"{MODELS}/Qwen2.5-7B-Instruct",
        lora_path=adapter("Note2Chat-MT"),
        turn_mode="multi",
        max_turn=30,
    ),
]

if __name__ == '__main__':
    run_experiments(experiments=RELEASED_EXPERIMENTS)
