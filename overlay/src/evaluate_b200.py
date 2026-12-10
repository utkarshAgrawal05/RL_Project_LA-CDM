"""Test-set evaluation of LA-CDM with the official protocol (src/evaluate.py + configure_grpo(eval_only=True)):
one rollout per patient, temperature 1.0, 256 tokens per completion, official metrics; repeated over seeds.

    python src/evaluate_b200.py --name trained --adapter <runs/main/step-N> --seeds 0 1 2 3 4
    python src/evaluate_b200.py --name zero_shot --seeds 0 1 2 3 4
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.b200_common import (  # noqa: E402
    CLASSES, DEFAULT_MODEL, EXP, LoRAvLLM, hard_exit, load_cfg, load_split, make_eval_environment, make_llm,
    run_eval, score_eval_rows, use_final_hypotheses,
)

KEYS = ([f"all/recall_{c}" for c in CLASSES] + ["mean_class_acc", "all/accuracy", "all/micro_f1", "all/macro_f1", "avg_diagnostic_cost",
        "avg_num_tests", "hypothesis_accuracy", "ece", "invalid_fraction", "none_fraction", "ignore/mean_class_acc",
        "ignore/micro_f1", "ignore/macro_f1"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir; omit for the untrained (zero-shot) model")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--split", default="test")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--temperature", type=float, default=1.0, help="official evaluate.py: getattr(cfg.training, 'temperature', 1.0)")
    ap.add_argument("--samples", type=int, default=1, help="official evaluate.py: num_generations=1")
    ap.add_argument("--vllm-mem", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save-text", action="store_true", help="store the full text of every trajectory (prompt, trajectory, DA turns)")
    ap.add_argument("--final-diagnosis", choices=["da", "ha"], default="da",
                    help="Score the DA diagnosis or use the last HA hypothesis at the same stopping point")
    ap.add_argument("--replay-from", type=Path, help="Score trajectories from an existing evaluation directory")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_cfg(args.overrides)
    out = EXP / "results" / args.split / args.name
    if args.replay_from:
        if args.replay_from.resolve() == out.resolve():
            ap.error("--replay-from and the output directory must differ")
        source = json.loads((args.replay_from / "summary.json").read_text())
        if source["split"] != args.split or not set(args.seeds).issubset(source["seeds"]):
            ap.error("the replay source must contain the requested split and seeds")
        if source.get("final_diagnosis", "da") != "da":
            ap.error("replay requires the original DA trajectories")
    out.mkdir(parents=True, exist_ok=True)
    if args.replay_from:
        adapter, n_patients = source["adapter"], source["n_patients"]
        temperature, samples = source["temperature"], source["samples_per_patient"]
    else:
        from transformers import AutoTokenizer
        from vllm.lora.request import LoRARequest
        ds = load_split(cfg, args.split)
        if args.limit:
            ds.data = ds.data.iloc[:args.limit]
        adapter, n_patients = args.adapter, len(ds)
        temperature, samples = args.temperature, args.samples
        tok = AutoTokenizer.from_pretrained(args.model)
        llm = make_llm(args.model, args.vllm_mem, 8192, cfg.training.seed, enable_lora=adapter is not None,
                       max_lora_rank=cfg.model.lora_r)
        lora = LoRARequest("eval", 1, str(Path(adapter).resolve())) if adapter else None
    test_costs_usd = dict(cfg.evaluation.test_costs_usd)
    per_seed = {}
    for s in args.seeds:
        t0 = time.time()
        if args.replay_from:
            with (args.replay_from / f"trajectories_seed{s}.jsonl").open() as stream:
                rows = [json.loads(line) for line in stream]
            if args.final_diagnosis == "ha":
                use_final_hypotheses(rows)
            m = score_eval_rows(rows, test_costs_usd)
        else:
            env = make_eval_environment(cfg)
            m = run_eval(env, LoRAvLLM(llm, lora, seed=s), ds, samples, temperature, cfg.training.max_completion_length,
                         s, test_costs_usd, tok, traj_out=out / f"trajectories_seed{s}.jsonl", save_text=args.save_text,
                         final_diagnosis=args.final_diagnosis)
        m["t_eval"] = round(time.time() - t0, 1)
        json.dump(m, open(out / f"metrics_seed{s}.json", "w"), indent=1)
        per_seed[s] = m
        print(f"[seed {s}] " + " ".join(f"{k}={m[k]:.4f}" for k in KEYS) + f" t={m['t_eval']}s", flush=True)
    summary = {"name": args.name, "adapter": adapter, "split": args.split, "n_patients": n_patients, "seeds": args.seeds,
               "temperature": temperature, "samples_per_patient": samples, "final_diagnosis": args.final_diagnosis,
               "mean": {k: float(np.mean([per_seed[s][k] for s in args.seeds])) for k in KEYS},
               "sd": {k: float(np.std([per_seed[s][k] for s in args.seeds], ddof=1)) if len(args.seeds) > 1 else 0.0 for k in KEYS}}
    if args.replay_from:
        summary["replay_from"] = str(args.replay_from.resolve())
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print("[summary] " + " ".join(f"{k}={summary['mean'][k]:.4f}+-{summary['sd'][k]:.4f}" for k in KEYS), flush=True)
    if not args.replay_from:
        hard_exit(0)


if __name__ == "__main__":
    main()
