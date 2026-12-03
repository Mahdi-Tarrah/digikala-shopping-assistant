#!/usr/bin/env sh
# Reproduce the reported evaluation on one consumer GPU with Ollama.
# Generator: Gemma 4 12B. Judge: a different family, run after generation so
# the two models never compete for GPU memory.
set -e
export PYTHONPATH=src
export LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=gemma4:12b ROUTER_MODEL=gemma4:12b LLM_REASONING=none
export JUDGE_BASE_URL=http://localhost:11434/v1 JUDGE_MODEL=${JUDGE_MODEL:-archive/qwen3.6:35b-a3b} JUDGE_REASONING=none

python -m dka.eval.sets
python -m dka.eval.run router manager compare qa discover retrieval search --defer-judge --workers 2
python -m dka.eval.run --judge-pending --workers 2
python -m dka.eval.judge_check
python -m dka.eval.report
