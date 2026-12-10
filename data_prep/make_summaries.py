"""Step 3 of the data pipeline: Mixtral-8x7B-Instruct summaries of every patient history (train/val/test).
    python make_summaries.py <data_dir>      (reads <data_dir>/raw_split/*.csv, writes <data_dir>/{split}.csv)"""
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts"))           # run from the LA-CDM working tree (env.sh does the cd)
from create_data_with_summaries import load_summarizer, summarize_histories  # noqa: E402

data = Path(sys.argv[1])
model = os.environ.get("SUMMARY_MODEL", "mistralai/Mixtral-8x7B-Instruct-v0.1")
llm, tok = load_summarizer(model, gpu_memory_utilization=0.85, max_model_len=4096)
for split in ["train", "val", "test"]:
    summarize_histories(data / "raw_split" / f"{split}.csv", data / f"{split}.csv", model, 512, model=llm, tokenizer=tok)
shutil.copy2(data / "raw_split" / "lab_test_mapping.csv", data / "lab_test_mapping.csv")
print("DONE", flush=True)
os._exit(0)  # do not wait for vLLM's shutdown
