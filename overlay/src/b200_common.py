"""Shared pieces of the LA-CDM port (train_b200.py / evaluate_b200.py).

The official trainer (src/trainer/cdm_grpo_trainer.py) is pinned to trl 0.15.2 / vLLM 0.8.1 / torch 2.6, which
have no kernels for the B200 (sm_100). These scripts run the *same* environment, prompts, dataset class, reward
functions, loss scheduler and metrics from this repository on the `grpo` conda env (torch 2.11 cu129, vLLM 0.26,
transformers 5.x) and re-implement only the trainer loop. vLLM serves the current LoRA adapter (hot-loaded from
disk after every optimizer step) instead of merging it into vLLM's weights.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch.utils.checkpoint import checkpoint

from src.dataset.mimic_cdm_dataset import MIMICCDMDataset
from src.environment.environment import Environment
from src.utils.metrics import calculate_classification_metrics

CODE = Path(__file__).resolve().parents[1]
EXP = CODE.parent
CLASSES = ["appendicitis", "cholecystitis", "diverticulitis", "pancreatitis"]
DEFAULT_MODEL = os.environ.get("LACDM_MODEL", "Qwen/Qwen2.5-7B-Instruct")  # HF id or local path

torch.backends.cuda.enable_cudnn_sdp(False)  # cuDNN SDPA re-plans per shape on this node (~18x slower)


def load_cfg(overrides=()):
    """Compose the official Hydra configs (configs/defaults.yaml) and point the data paths at $EXP/data."""
    with initialize_config_dir(config_dir=str(CODE / "configs"), version_base=None):
        cfg = compose(config_name="defaults", overrides=list(overrides))
    data = EXP / "data"
    cfg.dataset.train_data_file = str(data / "train.csv")
    cfg.dataset.val_data_file = str(data / "val.csv")
    cfg.dataset.test_data_file = str(data / "test.csv")
    cfg.dataset.lab_test_mapping_file = str(data / "lab_test_mapping.csv")
    return cfg


def load_split(cfg, split):
    path = {"train": cfg.dataset.train_data_file, "val": cfg.dataset.val_data_file, "test": cfg.dataset.test_data_file}[split]
    ds = MIMICCDMDataset(
        data_file=path,
        lab_test_mapping_file=cfg.dataset.lab_test_mapping_file,
        lab_tests=list(cfg.dataset.lab_tests),
        imaging_tests=list(cfg.dataset.imaging_tests),
        other_tests=list(cfg.dataset.other_tests),
        small_sample=cfg.dataset.small_sample,
    )
    return ds


def make_environment(cfg):
    """Same as src.utils.setup.prepare_environment (not imported: it pulls in wandb/bitsandbytes)."""
    prompt_template = (CODE / cfg.environment.prompt_template_file).read_text()
    hypothesis_prompt_template = None
    if cfg.environment.generate_hypothesis:
        hypothesis_prompt_template = (CODE / cfg.environment.hypothesis_prompt_template_file).read_text()
    return Environment(
        prompt_template=prompt_template,
        max_length=cfg.environment.max_length,
        max_steps=cfg.environment.max_steps,
        disease_list=list(cfg.dataset.disease_list),
        test_list=list(cfg.dataset.lab_tests) + list(cfg.dataset.imaging_tests) + list(cfg.dataset.other_tests),
        generate_hypothesis=cfg.environment.generate_hypothesis,
        hypothesis_prompt_template=hypothesis_prompt_template,
        generate_confidence_calibration=cfg.environment.generate_confidence_calibration,
        seed=cfg.training.seed,
    )


def make_eval_environment(cfg):
    """Environment for evaluation: identical, except the end-of-episode confidence-calibration sample (only used
    for the training loss) is skipped."""
    env = make_environment(cfg)
    env._sample_pair = lambda *a, **k: None
    return env


def make_reward_functions(cfg):
    return [instantiate(rf) for rf in cfg.reward_function.reward_functions], instantiate(cfg.reward_function.conf_cal_reward_func)


def make_llm(model_path, gpu_mem, max_model_len, seed, enable_lora=True, max_lora_rank=8, logprobs_mode=None):
    from vllm import LLM
    kwargs = dict(model=model_path, dtype="bfloat16", gpu_memory_utilization=gpu_mem, max_model_len=max_model_len,
                  enable_prefix_caching=True, seed=seed, attention_backend="TRITON_ATTN")
    if logprobs_mode:
        kwargs["logprobs_mode"] = logprobs_mode
    if enable_lora:
        kwargs.update(enable_lora=True, max_lora_rank=max_lora_rank, max_loras=1)
    return LLM(**kwargs)


class LoRAvLLM:
    """The object the official Environment calls `.generate()` / `.get_tokenizer()` on: a vLLM `LLM` that always
    generates with the current LoRA adapter (None = base model)."""

    def __init__(self, llm, lora_request=None, seed=None):
        self.llm = llm
        self.lora_request = lora_request
        self.seed = seed          # evaluation: give every request its own derived seed (reproducible, independent)
        self._n = 0

    def generate(self, prompts, sampling_params=None, use_tqdm=False):
        if len(prompts) == 0:
            return []
        if self.seed is not None:
            params = []
            for _ in prompts:
                p = sampling_params.clone()
                p.seed = self.seed * 1_000_003 + self._n
                self._n += 1
                params.append(p)
            sampling_params = params
        return self.llm.generate(prompts, sampling_params=sampling_params, use_tqdm=use_tqdm, lora_request=self.lora_request)

    def get_tokenizer(self):
        return self.llm.get_tokenizer()


def sampling_params(temperature, max_tokens, seed=None):
    """Official: SamplingParams(temperature, max_tokens) + stop at "Observation:" (stop string not returned)."""
    from vllm import SamplingParams
    return SamplingParams(temperature=temperature, max_tokens=max_tokens, stop=["Observation:"],
                          include_stop_str_in_output=False, seed=seed)


def _chunk_logp(h, tgt, lm_head):
    logits = lm_head(h).float()
    return logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def seq_logps(model, ids, n_keep, chunk=1024):
    """Log-probs of the last n_keep tokens of one unpadded sequence (1-D LongTensor on cuda) under `model`
    (a PeftModel; wrap in `model.disable_adapter()` for the reference policy). Same quantity as the official
    `_get_per_token_logps` (computed in fp32; the vocabulary projection is chunked + checkpointed so a
    [n_keep, 152k] fp32 tensor is never kept for backward)."""
    base = model.get_base_model()
    h = base.model(input_ids=ids.unsqueeze(0), use_cache=False).last_hidden_state[0]
    T = ids.numel()
    h = h[T - n_keep - 1:T - 1]
    tgt = ids[T - n_keep:]
    parts = [checkpoint(_chunk_logp, h[c:c + chunk], tgt[c:c + chunk], base.lm_head, use_reentrant=False)
             for c in range(0, n_keep, chunk)]
    return torch.cat(parts)


def first_pad_cut(ids, pad_id):
    """Official `_mask_after_first_pad`: tokens from the first pad token on are neither attended nor scored.
    For an unpadded sequence that is the same as cutting it there. Returns the kept length."""
    for i, t in enumerate(ids):
        if t == pad_id:
            return i
    return len(ids)


def episode_metrics(preds, labels, ece_triplets, provided_tests, test_costs_usd):
    """Official metrics (src.utils.metrics.calculate_classification_metrics) + the evaluation-time cost metrics
    from CDMGRPOTrainer.log + the paper's 'Mean' column (mean of class-wise accuracies, None = wrong)."""
    m = calculate_classification_metrics(predictions=preds, labels=labels, ece_triplets=ece_triplets)
    n = len(provided_tests)
    m["avg_diagnostic_cost"] = sum(sum(test_costs_usd.get(t.lower(), 0) for t in tests) for tests in provided_tests) / n
    m["avg_num_tests"] = sum(len(t) for t in provided_tests) / n
    m["mean_class_acc"] = float(np.mean([m[f"all/recall_{c}"] for c in CLASSES]))
    m["ignore/mean_class_acc"] = float(np.mean([m[f"ignore/recall_{c}"] for c in CLASSES]))
    m["n_episodes"] = n
    return m


def use_final_hypotheses(rows):
    """Use the last HA response as the diagnosis for each completed rollout."""
    for row in rows:
        hypotheses = row["hypotheses"]
        last = hypotheses[-1] if hypotheses else None
        row["da_diagnosis"] = row["diagnosis"]
        row["da_invalid"] = row["invalid"]
        row["diagnosis"] = last if last in CLASSES else None
        row["invalid"] = row["diagnosis"] is None


def score_eval_rows(rows, test_costs_usd):
    predictions = [row["diagnosis"] for row in rows]
    labels = [row["label"] for row in rows]
    triplets = [(h, c, row["label"]) for row in rows for h, c in zip(row["hypotheses"], row["confidences"])]
    provided = [row["provided_tests"] for row in rows]
    metrics = episode_metrics(predictions, labels, triplets, provided, test_costs_usd)
    metrics["invalid_fraction"] = sum(row["invalid"] for row in rows) / len(rows)
    return metrics


def run_eval(env, llm, dataset, samples_per_patient, temperature, max_tokens, seed, test_costs_usd, tok,
             chunk_patients=60, traj_out=None, save_text=False, final_diagnosis="da"):
    """Roll out every patient `samples_per_patient` times with the official Environment and score with the
    official metrics. Patients are batched through vLLM (official evaluation runs them one at a time); ECE
    triplets / labels are taken per trajectory, which is what the official per-patient loop produces. The
    end-of-episode confidence-calibration sample (training-only) is skipped.
    save_text: each trajectory row also gets the full text - "prompt" (chat-formatted initial prompt), "trajectory"
    (everything after it: decision-agent turns, hypothesis lines, observations; cut at the first pad token) and
    "da_turns" (the decision agent's own generations, in order)."""
    from trl.data_utils import maybe_apply_chat_template
    sp = sampling_params(temperature, max_tokens, seed=None)
    rows = []
    items = [dataset[i] for i in range(len(dataset))]
    for start in range(0, len(items), chunk_patients):
        inputs = [dict(it) for it in items[start:start + chunk_patients] for _ in range(samples_per_patient)]
        inputs = env.construct_prompt(inputs)
        prompts_text = [maybe_apply_chat_template(x, tok)["prompt"] for x in inputs]
        out = env.run(prompts_text, inputs, llm, sp, tok)
        for j, (x, kw, hyps, confs) in enumerate(zip(inputs, out.reward_function_kwargs, out.ha_hypotheses_lists, out.ha_confidences_lists)):
            rows.append({"patient_id": int(x["patient_id"]), "label": x["condition"], "diagnosis": kw["diagnosis"],
                         "invalid": kw["invalid"], "provided_tests": kw["provided_tests"], "request_count": kw["request_count"],
                         "hypotheses": hyps, "confidences": confs})
            if save_text:
                comp = list(out.completion_ids[j])
                cm = (list(out.completion_mask[j]) + [False] * len(comp))[:len(comp)]
                k = first_pad_cut(comp, tok.pad_token_id)
                comp, cm = comp[:k], cm[:k]
                turns, a = [], None
                for t_i, (tid, m_) in enumerate(zip(comp, cm)):
                    if m_ and a is None:
                        a = t_i
                    if not m_ and a is not None:
                        turns.append(tok.decode(comp[a:t_i])); a = None
                if a is not None:
                    turns.append(tok.decode(comp[a:]))
                rows[-1].update({"prompt": tok.decode(list(out.initial_prompt_ids[j])), "trajectory": tok.decode(comp),
                                 "da_turns": turns})
    if final_diagnosis == "ha":
        use_final_hypotheses(rows)
    m = score_eval_rows(rows, test_costs_usd)
    if traj_out is not None:
        with open(traj_out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    return m


def hard_exit(code=0):
    """Exit without waiting for vLLM's shutdown (it can hang and keep the GPU memory on this node), killing the
    EngineCore child processes first so they do not linger as orphans holding memory."""
    import psutil
    for child in psutil.Process().children(recursive=True):
        try:
            child.kill()
        except psutil.Error:
            pass
    os._exit(code)
