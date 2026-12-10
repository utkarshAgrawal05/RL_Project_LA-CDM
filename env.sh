# Common environment for every script in this repository. Edit the three paths below if needed.
export REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LACDM_MODEL="${LACDM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"          # HF id or local path of the backbone
export SUMMARY_MODEL="${SUMMARY_MODEL:-mistralai/Mixtral-8x7B-Instruct-v0.1}"  # history summaries (data prep only)
export PY="${PY:-python}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # the FlashInfer sampler failed on our GPU stack; vLLM falls back to PyTorch sampling
cd "$REPO/LA-CDM"                      # the upstream checkout created by setup.sh (our files are copied into it)
