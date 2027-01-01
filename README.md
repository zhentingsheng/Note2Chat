# Note2Chat: Improving LLMs for Multi-Turn Clinical History Taking Using Medical Notes

This repository includes the code for AAAI26 Paper: 

"[Note2Chat: Improving LLMs for Multi-Turn Clinical History Taking Using Medical Notes](https://arxiv.org/abs/2601.21551)"

## Overview
![](assets/Note2Chat.jpg)

## Models

| Model | Setting | Hugging Face |
|---|---|---|
| **Note2Chat-ST** | Single-turn reasoning | [youngzhou12/Note2Chat-ST](https://huggingface.co/youngzhou12/Note2Chat-ST) |
| **Note2Chat-MT** | Multi-turn | [youngzhou12/Note2Chat-MT](https://huggingface.co/youngzhou12/Note2Chat-MT) |

Both are rank-16 LoRA adapters for [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct). Each one combines the SFT and DPO updates, so no merging is needed. The models are for research use.

### Quick start

Set up ENV 1 from [Setup](#setup), then run this from the repository root:

```python
import sys; sys.path.insert(0, "src")
from prompts.doctor import get_doctor_system_prompt
from simulator.doctor_agent import DoctorAgent

if __name__ == "__main__":
    doctor = DoctorAgent("Qwen/Qwen2.5-7B-Instruct", "youngzhou12/Note2Chat-ST", max_turn=26)
    conversation = [
        {"role": "system", "content": get_doctor_system_prompt("v1")},
        {"role": "user", "content": "I've had a bad stomach ache since yesterday."},
    ]
    print(doctor.generate_responses_in_batches([conversation], turn_mode="single")[0])
```

For Note2Chat-MT, use `max_turn=30` and `turn_mode="multi"`.

## Dataset
The Note2Chat dataset has been submitted to PhysioNet and is presently under review. 

Further updates will be provided soon.

## Setup

To use or evaluate the released models, you only need ENV 1 and the Qwen models (steps 1, 2 and 4). Then go to [Reproduce the paper results](#reproduce-the-paper-results). The other steps are for training.

### 1. Clone the Repository
```bash
git clone https://github.com/zhentingsheng/Note2Chat.git
cd Note2Chat
```

### 2. Setup the environment

ENV 1: Inference environment (vllm)
```bash
conda create -n vllm python=3.10 -y
conda activate vllm

pip install -r requirements.txt

export OPENAI_API_KEY="your_api_key_here"

conda deactivate
```

ENV 2: DPO training environment (dpo)
```bash
conda create -n dpo python=3.10 -y
conda activate dpo

pip install -r requirements-dpo.txt

conda deactivate
```

### 3. Setup llama-factory
```bash
git clone https://github.com/hiyouga/llama-factory.git
cd llama-factory
```
Set up the environment for llama-factory.


### 4. Download the necessary models

- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [Qwen2.5-32B-Instruct-GPTQ-Int8](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8)

Download the necessary models into the `models` directory:

```bash
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir models/Qwen2.5-7B-Instruct
huggingface-cli download Qwen/Qwen2.5-32B-Instruct-GPTQ-Int8 --local-dir models/Qwen2.5-32B-Instruct-GPTQ-Int8
```

### 5. Data Acquisition

#### Data Source
Obtain clinical case data from the [PhysioNet MIMIC-IV](https://physioNet.org/content/mimiciv/3.1/) database.

#### Data Files
The following note ID files are provided in the `data/note_ids/` directory:
- `trainset_note_ids.csv` - List of note IDs for the training set
- `testset_note_ids.csv` - List of note IDs for the test set

#### Required Clinical Fields
Using the provided note IDs, extract the following key clinical information from the MIMIC-IV database:
- **Chief Complaint** - The patient's primary reason for seeking medical care
- **History of Present Illness** - Detailed chronology of the current medical condition
- **Final Diagnosis** - The physician's conclusive diagnosis

#### Extraction Procedure
1. Access the [MIMIC-IV database](https://physioNet.org/content/mimiciv/3.1/)
2. Complete required certification and data use agreement registration
3. Query discharge summary records using the provided note ID lists
4. Parse and extract the three specified clinical fields from the retrieved records
5. Save the extracted data to data/notes/ directory with the following CSV files:
- `notes.csv` - Training set and Test set clinical notes

    **CSV Schema:**
    `notes.csv` contains the following columns:
    - `note_id` - Unique identifier for each clinical note
    - `chief_complaint` - Extracted chief complaint section
    - `history_of_present_illness` - Extracted history of present illness section
    - `final_diagnosis` - Extracted final diagnosis section

    **File Structure:**
    ```
    data/
    ├── note_ids/
    │   ├── trainset_note_ids.csv
    │   └── testset_note_ids.csv
    └── notes/
        └── notes.csv
    ```

## Reproduce the paper results

This evaluates the released models on the 500 test cases. No training and no OpenAI API key are needed. It uses three GPUs: two for the Qwen2.5-32B patient agent and judge, and one for the Note2Chat doctor.

**1. Models.** Download the two Qwen models (step 4 above) into `models/`. The Note2Chat adapters are downloaded from Hugging Face automatically, or read from `adapters/Note2Chat-ST` and `adapters/Note2Chat-MT` if those folders exist.

**2. Data.** The test cases are derived from MIMIC-IV and will be released on PhysioNet soon. Place the dataset files as follows:

```
data/
├── note_ids/testset_note_ids.csv          # included in this repository
├── gpt_dialogues/<note_id>.json           # test cases
└── processed/
    ├── hpi_sentences.jsonl
    ├── hpi_sentence_categories.json
    └── chief_complaint_hit_sentences/<note_id>.json
```

**3. Run.**

```bash
conda activate vllm
PATIENT_GPUS=0,1 DOCTOR_GPU=2 bash scripts/reproduce_note2chat.sh
```

Dialogues are saved to `results/`, summaries to `reports/`, and the scores are printed next to the paper's:

| Model | Recall | Precision | F1 | Top-1 | Turns |
|---|---|---|---|---|---|
| Note2Chat-ST | 46.2 | 54.5 | 46.1 | 70.0 | 17.3 |
| Note2Chat-MT | 55.4 | 41.8 | 43.8 | 62.0 | 27.5 |

Responses are sampled at temperature 0.7. An interrupted run continues where it stopped. To start again, delete `results/Note2Chat-ST` and `results/Note2Chat-MT`. Set `PATIENT_PORT` if port 8001 is already in use, and `LOCAL_MAX_WORKERS` (default 5) higher to send more parallel requests to the patient model.

## Experiment Scripts

Once your environment is set up, you can run the experiments:

### 0. Data Preprocessing

```bash
bash scripts/preprocessing.sh
```

### 1. Note2Chat Data Curation - Decision Tree-Guided Generation and Refinement Pipeline

```bash
bash scripts/dialogue_synthesis.sh
```

### 2. Note2Chat Model Training - Three-stage Fine-tuning Strategy

#### 2.1 Multi-turn

##### SFT
```bash
bash sft/multi_turn_sft_gpt.sh
```
##### Self-Augmented Trajectory Sampling
```bash
bash scripts/multi_turn_sampling.sh
bash sft/multi_turn_sft_gpt_sampling.sh
```
##### DPO

```bash
conda activate dpo
bash dpo/run_multi_turn_dpo.sh
```

#### 2.2 Single-turn

##### SFT
```bash
bash scripts/single_turn_add_thought.sh
bash sft/single_turn_sft_gpt.sh
```

##### Self-Augmented Trajectory Sampling
```bash
bash sft/single_turn_sft_gpt_sampling.sh
```

##### DPO
```bash
bash scripts/single_turn_sampling.sh
bash scripts/single_turn_sampling_eval.sh
bash dpo/run_single_turn_dpo.sh
```

#### 2.3 Combine the adapters

DPO is trained on top of the first-stage SFT model. To get one adapter that loads directly on Qwen2.5-7B-Instruct, like the released models, combine the two:

```bash
python src/combine_adapters.py \
    --sft_adapter adapters/my_single_turn_qwen2.5_7b_sft \
    --dpo_adapter adapters/my_single_turn_qwen2.5_7b_sft_sampling_dpo/output \
    --output adapters/my_Note2Chat-ST
```

### 3. Run Evaluation
- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
- [DeepSeek-R1-0528-Qwen3-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B)
- [HuatuoGPT-o1-8B](https://huggingface.co/FreedomIntelligence/HuatuoGPT-o1-8B)
- [MedGemma-4B-it](https://huggingface.co/google/medgemma-4b-it)
- [MedGemma-27B-text-it](https://huggingface.co/google/medgemma-27b-text-it)

Download these models into the `models` directory.

```bash
bash scripts/evaluation.sh
```

## Citation
If `Note2Chat` has been beneficial to your research and work, please cite our work using the following format:

```
@inproceedings{zhou2026note2chat,
  title={Note2Chat: Improving LLMs for Multi-Turn Clinical History Taking Using Medical Notes},
  author={Zhou, Yang and Sheng, Zhenting and Tan, Mingrui and Song, Yuting and Zhou, Jun and Kwan, Yu Heng and Low, Lian Leng and Bai, Yang and Liu, Yong},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  pages ={35149--35157},
  year={2026}
}
