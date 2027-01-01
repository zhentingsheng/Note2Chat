#!/bin/bash
# Reproduce the Note2Chat-ST and Note2Chat-MT test-set results.
# Run from the repository root inside the inference environment (ENV 1).
#
#   bash scripts/reproduce_note2chat.sh                  # both models
#   bash scripts/reproduce_note2chat.sh 'Note2Chat-ST'   # one model
#
# PATIENT_GPUS: two GPUs for the Qwen2.5-32B patient agent and judge.
# DOCTOR_GPU:   one GPU for the Note2Chat doctor.
# PATIENT_PORT: port of the patient model server (default 8001).
set -eo pipefail

PATIENT_GPUS=${PATIENT_GPUS:-0,1}
DOCTOR_GPU=${DOCTOR_GPU:-2}
export PATIENT_PORT=${PATIENT_PORT:-8001}
PATIENT_MODEL=models/Qwen2.5-32B-Instruct-GPTQ-Int8
FILTER=${1:-Note2Chat-*}

for path in "$PATIENT_MODEL" models/Qwen2.5-7B-Instruct data/gpt_dialogues \
  data/processed/hpi_sentences.jsonl data/processed/hpi_sentence_categories.json \
  data/processed/chief_complaint_hit_sentences; do
  [ -e "$path" ] || { echo "Missing $path (see 'Reproduce the paper results' in README.md)"; exit 1; }
done

mkdir -p logs
if curl -sf "http://localhost:$PATIENT_PORT/v1/models" > /dev/null; then
  echo "Using the patient model server already running on port $PATIENT_PORT"
else
  echo "Starting the patient model server (log: logs/patient_server.log)"
  CUDA_VISIBLE_DEVICES=$PATIENT_GPUS python -m vllm.entrypoints.openai.api_server \
    --model "$PATIENT_MODEL" --max-model-len 16384 --gpu-memory-utilization 0.8 \
    --tensor-parallel-size 2 --host 127.0.0.1 --port $PATIENT_PORT > logs/patient_server.log 2>&1 &
  SERVER_PID=$!
  trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
  until curl -sf "http://localhost:$PATIENT_PORT/v1/models" > /dev/null; do
    kill -0 $SERVER_PID 2>/dev/null || { echo "The server failed to start:"; tail -n 20 logs/patient_server.log; exit 1; }
    sleep 5
  done
fi

export PYTHONPATH=./src
CUDA_VISIBLE_DEVICES=$DOCTOR_GPU python src/pipelines/released_models_experiments.py --filter "$FILTER"
python src/evaluation/compare_with_paper.py
