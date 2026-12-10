"""LA-CDM training on one GPU: re-implementation of src/trainer/cdm_grpo_trainer.py (CDMGRPOTrainer, trl 0.15.2)
on vLLM 0.26 + transformers 5 (see src/b200_common.py for why).

What is kept exactly as in the official trainer / configs (configs/*.yaml are the upstream files):
  * one training step = ONE patient x num_generations (8) rollouts of the official Environment (RepeatRandomSampler
    order: one torch.randperm per epoch, seed 269), temperature 0.9 (trl 0.15.2 GRPOConfig default), 256 tokens per
    completion, stop at "Observation:";
  * the 8-row group is processed in per_device_train_batch_size (2) mini-batches; every tensor of the step (DA,
    HA-SFT, confidence-calibration) is sliced [i*B:(i+1)*B] for i < 8 // B, so HA-SFT sees at most the first 8 of the
    de-duplicated hypothesis prompts, exactly as the official training_step;
  * the LossScheduler is stepped at the LAST mini-batch of every step (so a phase switch happens inside that step);
    initial loss weights da=1, ha_sft=0, ha_conf_cal=0;
  * DA loss: GRPO with group-normalised advantages (r - mean) / (std + 1e-4), single on-policy update
    (ratio exp(lp - lp.detach())), k3 KL to the base model (adapter disabled), beta 0.04, loss_type dr_grpo:
    ((sum_t loss * mask) / (B * max_length)).mean() per mini-batch, max_length = environment.max_length (4096);
  * HA-SFT: cross entropy on "Hypothesis: <true dx>\\nConfidence: 0<eos>" with the "0" token ignored, token-weighted
    over the mini-batch rows; confidence calibration: GRPO on 8 sampled confidences for one random
    (hypothesis, prompt) pair, log-score reward scaled to [-1, 1], same dr_grpo normalisation;
  * AdamW (weight decay 0) lr 1e-5 constant, gradient clipping 1.0 (HF Trainer default), LoRA r8 / a16 / dropout
    0.1 on q,k,v,o,gate,up,down, bf16 base weights (no quantisation), gradient checkpointing.

Deliberate change (design decision): the policy-gradient forward pass conditions on the exact first prompt
of each rollout. The official code builds that prompt from the chat text *before* the environment fills in
`{first_hypothesis}` (so the loss saw the literal placeholder, not the first hypothesis) and left-truncates it to
max_prompt_length = 1024 tokens; vLLM generated from the full prompt. `--official-context` restores that behaviour.

    python src/train_b200.py --run main
"""
import argparse
import copy
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.b200_common import (DEFAULT_MODEL, EXP, LoRAvLLM, first_pad_cut, hard_exit, load_cfg, load_split, make_environment,  # noqa: E402
                             make_eval_environment, make_llm, make_reward_functions, run_eval, sampling_params,
                             seq_logps)
from src.trainer.loss_scheduler import LossScheduler  # noqa: E402


def group_advantages(rewards):
    r = torch.tensor(rewards, dtype=torch.float32)
    return ((r - r.mean()) / (r.std() + 1e-4)).tolist(), r.std().item()


def turn_spans(mask):
    """[(start, end)] of the decision-agent token runs, and the boundary index after each (None if no env text follows)."""
    spans, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            k = j
            while k < n and not mask[k]:
                k += 1
            spans.append((i, j, k if k > j else None))
            i = k
        else:
            i += 1
    return spans


# ---- VinePPO (--vine; Kazemnejad et al. 2024, arXiv 2410.01679), design decision ---------------------------
# Architecture, prompts, schedule, rewards and the HA phases unchanged; only the decision agent's advantage changes:
#   the environment state after every decision-agent turn (official env.step, episode not finished) is snapshotted;
#   V(snapshot) = mean episode reward (official reward functions) of K continuations of the CURRENT policy from it
#   (official Environment loop: hypothesis agent + decision agent, same sampling params); V(start) = mean reward of the
#   G=8 group episodes; turn k's advantage = V(after turn k) - V(before turn k), the last turn's = R - V(before it);
#   a last generation that is empty (only an end token, stripped by the official env; episode invalid) is merged into
#   the previous turn (that turn gets R - V(before it)); every token of turn k gets its advantage, scaled by 1 / (EMA 0.9 of the per-step RMS of the turn advantages + 1e-4) (design
#   choice: running-average scale); continuations only in steps where the DA loss is active.
def vine_install(env):
    orig = env.step
    env._vine_orig_step, env._vine_log, env._vine_on = orig, [], False

    def step(trajectory, step_idx, tokenizer):
        orig(trajectory, step_idx, tokenizer)
        if env._vine_on:
            env._vine_log.append((trajectory, step_idx, None if trajectory.completed else copy.deepcopy(trajectory)))
    env.step = step


def vine_continue(env, starts, model, sp, tok, K):
    """K continuations of the current policy from each (snapshot, step index) with the official loop; returns them
    (completed trajectories). HA prompts made here are kept out of the HA-SFT rows."""
    saved = env.ha_prompt_ids
    env.ha_prompt_ids = []
    trajs = []
    for snap, s in starts:
        for _ in range(K):
            t = copy.deepcopy(snap)
            t._vine_next = s + 1
            trajs.append(t)
    while not all(t.completed for t in trajs):
        act = [t for t in trajs if not t.completed]
        prompts = env._generate_hypothesis(act, model, sp, tok) if env.generate_hypothesis else [t.text for t in act]
        outs = model.generate(prompts, sampling_params=sp, use_tqdm=False)
        for o, t in zip(outs, act):
            t.update_output(o, tok)
        for t in act:
            env._vine_orig_step(t, t._vine_next, tok)
            t._vine_next += 1
    env.ha_prompt_ids = saved
    return trajs


# ---- GiGPO (--gigpo; Feng et al. 2025, arXiv 2505.10978), design decision ---------------------------------
# Architecture, prompts, schedule, rewards, loss (dr_grpo, k3 KL) and the HA phases unchanged; only the decision
# agent's advantage changes:
#   A^E(i)     = LA-CDM's episode advantage (R_i - mean) / (std + 1e-4) over the G=8 group (= GiGPO's std-normalised A^E);
#   anchor     = frozenset of the tests OBTAINED so far (trajectory.provided_tests, lower-cased) before each DA turn,
#                recorded by wrapping env.step (design choice: "tests obtained so far" = the anchor state);
#   R_t        = gamma^(n_i-1-t) * R_i (the official reward is terminal, so the discounted return is the discounted R);
#   step group = all (trajectory, turn) pairs of the G rollouts that share an anchor (several turns of one trajectory
#                can share one, e.g. after asking for an unavailable test); A^S = (R_t - mean) / (std ddof=1 + 1e-4)
#                within the group, 0 for a singleton group (not specified in the paper);
#   every token of DA turn t of trajectory i gets A^E(i) + omega * A^S(i, t). gamma 0.95, omega 1 (paper defaults).
#   A last generation that is empty (only a stripped end token, episode invalid) has no tokens: its A^S is dropped.
def gigpo_install(env):
    orig = env.step
    env._gigpo_log = []

    def step(trajectory, step_idx, tokenizer):
        env._gigpo_log.append((trajectory, frozenset(t.lower() for t in trajectory.provided_tests)))
        orig(trajectory, step_idx, tokenizer)
    env.step = step


def gigpo_step_advantages(log, G, rewards, gamma):
    """Per trajectory: list of A^S per DA turn (in turn order); plus the anchors and logging stats."""
    from collections import defaultdict
    idx, anchors = {}, [[] for _ in range(G)]
    for t_, a in log:
        if id(t_) not in idx:
            idx[id(t_)] = len(idx)
        anchors[idx[id(t_)]].append(a)
    ret = [[gamma ** (len(an) - 1 - k) * rewards[i] for k in range(len(an))] for i, an in enumerate(anchors)]
    groups = defaultdict(list)
    for i in range(G):
        for k, a in enumerate(anchors[i]):
            groups[a].append((i, k))
    AS = [[0.0] * len(an) for an in anchors]
    n_single = 0
    for mem in groups.values():
        if len(mem) < 2:
            n_single += 1
            continue
        v = np.array([ret[i][k] for i, k in mem])
        z = (v - v.mean()) / (v.std(ddof=1) + 1e-4)
        for (i, k), x in zip(mem, z):
            AS[i][k] = float(x)
    n_turns = sum(len(a) for a in anchors)
    flat = [x for a in AS for x in a]
    stats = {"gigpo/turns": n_turns / G, "gigpo/groups": len(groups), "gigpo/singleton_turn_frac": n_single / max(1, n_turns),
             "gigpo/mean_group_size": n_turns / max(1, len(groups)), "gigpo/abs_AS": float(np.mean(np.abs(flat))) if flat else 0.0}
    return AS, anchors, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--epochs", type=float, default=None, help="default: training.num_train_epochs (2)")
    ap.add_argument("--max-steps", type=int, default=0, help="0 = epochs x len(train)")
    ap.add_argument("--phase-steps", type=int, default=0, help="override the 100-step phase length (smoke tests only)")
    ap.add_argument("--temperature", type=float, default=0.9, help="trl 0.15.2 GRPOConfig default, used by the official run")
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--val-limit", type=int, default=0, help="0 = whole validation split")
    ap.add_argument("--val-samples", type=int, default=8, help="official in-training eval: num_generations rollouts per patient")
    ap.add_argument("--no-val-at-start", action="store_true")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--vllm-mem", type=float, default=0.35)
    ap.add_argument("--vllm-max-len", type=int, default=8192)
    ap.add_argument("--official-context", action="store_true", help="replicate the official loss-context bugs (see docstring)")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<run>/state.pt")
    ap.add_argument("--deadline", default=None, help="local 'YYYY-mm-dd HH:MM': checkpoint, validate and stop")
    ap.add_argument("--vine", action="store_true", help="VinePPO per-turn advantages for the decision agent (see vine_install)")
    ap.add_argument("--vine-k", type=int, default=8, help="Monte-Carlo continuations per snapshot")
    ap.add_argument("--gigpo", action="store_true", help="GiGPO step-level advantages for the decision agent (see gigpo_install)")
    ap.add_argument("--gigpo-omega", type=float, default=1.0)
    ap.add_argument("--gigpo-gamma", type=float, default=0.95)
    ap.add_argument("overrides", nargs="*", help="Hydra overrides for the official configs")
    args = ap.parse_args()
    assert not (args.vine and args.gigpo), "--vine and --gigpo are alternatives (neither = LA-CDM's GRPO)"

    cfg = load_cfg(args.overrides)
    seed = cfg.training.seed
    G = cfg.training.num_generations
    B = cfg.training.per_device_train_batch_size * 1  # * n_gpu
    L = cfg.environment.max_length
    beta = cfg.training.beta
    assert cfg.training.loss_type == "dr_grpo"
    phases = [dict(p) for p in cfg.training.loss_schedule.phases]
    if args.phase_steps:
        for p in phases:
            p["steps"] = args.phase_steps
    random.seed(seed)
    torch.manual_seed(seed)

    run_dir = EXP / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)

    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl.data_utils import maybe_apply_chat_template
    from vllm.lora.request import LoRARequest

    train_ds = load_split(cfg, "train")
    val_ds = load_split(cfg, "val")
    if args.val_limit:
        val_ds.data = val_ds.data.iloc[:args.val_limit]
    env = make_environment(cfg)
    if args.vine:
        vine_install(env)
    if args.gigpo:
        gigpo_install(env)
    eval_env = make_eval_environment(cfg)
    reward_funcs, conf_cal_reward = make_reward_functions(cfg)
    test_costs_usd = dict(cfg.evaluation.test_costs_usd)

    epochs = args.epochs if args.epochs is not None else cfg.training.num_train_epochs
    total_steps = args.max_steps or int(epochs * len(train_ds))
    gen = torch.Generator()
    gen.manual_seed(seed)
    order = []
    while len(order) < total_steps:  # RepeatRandomSampler: a fresh permutation per epoch from one seeded generator
        order += torch.randperm(len(train_ds), generator=gen).tolist()

    llm = make_llm(args.model, args.vllm_mem, args.vllm_max_len, seed, enable_lora=True, max_lora_rank=cfg.model.lora_r)
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id
    zero_id = tok.encode("0", add_special_tokens=False)[0]
    sp = sampling_params(args.temperature, cfg.training.max_completion_length)

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    state = None
    if args.resume and (run_dir / "state.pt").exists():
        state = torch.load(run_dir / "state.pt", weights_only=False)
        model = PeftModel.from_pretrained(base, state["adapter"], is_trainable=True)
        print(f"[resume] from {state['adapter']} at step {state['step']}", flush=True)
    else:
        model = get_peft_model(base, LoraConfig(
            r=cfg.model.lora_r, lora_alpha=cfg.model.lora_alpha, lora_dropout=cfg.model.lora_dropout,
            target_modules=list(cfg.model.lora_target_modules), bias=cfg.model.lora_bias,
            task_type=cfg.model.lora_task_type))
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.training.learning_rate, weight_decay=0.0)
    scheduler = LossScheduler(phases=phases, repeat=cfg.training.loss_schedule.get("repeat", True))
    weights = {"da_loss_weight": float(cfg.training.da_loss_weight), "ha_sft_loss_weight": float(cfg.training.ha_sft_loss_weight),
               "ha_conf_cal_loss_weight": 0.0}
    start_step, best = 1, None
    if state is not None:
        opt.load_state_dict(state["optimizer"])
        scheduler.current_step = state["scheduler"]["current_step"]
        scheduler.current_phase_idx = state["scheduler"]["current_phase_idx"]
        scheduler.steps_in_current_phase = state["scheduler"]["steps_in_current_phase"]
        weights = state["weights"]
        env._rng.setstate(state["env_rng"])
        start_step = state["step"] + 1
        best = state.get("best")
    vine_ema = state.get("vine_ema") if state is not None else None

    lora_counter = [state["lora_counter"] if state else 0]

    def publish():
        d = run_dir / f"live_{lora_counter[0] % 2}"
        model.save_pretrained(d)
        lora_counter[0] += 1
        return LoRARequest(f"lacdm-{lora_counter[0]}", lora_counter[0], str(d))

    llm_lora = LoRAvLLM(llm, publish())
    json.dump({"args": vars(args), "cfg": __import__("omegaconf").OmegaConf.to_container(cfg, resolve=True),
               "total_steps": total_steps, "G": G, "B": B, "L": L, "phases": phases}, open(run_dir / "train_config.json", "w"), indent=1)
    log_f = open(run_dir / "train_log.jsonl", "a")
    samples_f = open(run_dir / "samples.jsonl", "a")

    def validate(step):
        t0 = time.time()
        m = run_eval(eval_env, llm_lora, val_ds, args.val_samples, args.temperature, cfg.training.max_completion_length,
                     seed, test_costs_usd, tok)
        m["t_val"] = round(time.time() - t0, 1)
        return m

    if start_step == 1 and not args.no_val_at_start:
        v = validate(0)
        log_f.write(json.dumps({"step": 0, "val": v}) + "\n"); log_f.flush()
        print(f"[val step 0] mean_class_acc={v['mean_class_acc']:.4f} acc={v['all/accuracy']:.4f} "
              f"ha_acc={v['hypothesis_accuracy']:.4f} ece={v['ece']:.4f} cost={v['avg_diagnostic_cost']:.0f} "
              f"invalid={v['invalid_fraction']:.3f} t={v['t_val']}s", flush=True)

    n_mb = G // B
    for step in range(start_step, total_steps + 1):
        t0 = time.time()
        item = train_ds[order[step - 1]]
        inputs = env.construct_prompt([dict(item) for _ in range(G)])
        prompts_text = [maybe_apply_chat_template(x, tok)["prompt"] for x in inputs]
        if args.vine:
            w_next, _ = copy.deepcopy(scheduler).step()
            env._vine_on = bool(w_next["da_loss_weight"] or (n_mb > 1 and weights["da_loss_weight"]))
            env._vine_log = []
        if args.gigpo:
            env._gigpo_log = []
        out = env.run(prompts_text, inputs, llm_lora, sp, tok)
        t_roll = time.time() - t0

        # ---- decision agent: rewards, advantages, sequences --------------------------------------------------
        reward_kwargs = {k: [x[k] for x in inputs] for k in inputs[0] if k not in ("prompt", "completion")}
        reward_kwargs.update({k: [kw[k] for kw in out.reward_function_kwargs] for k in out.reward_function_kwargs[0]})
        completions_text = [tok.decode(c, skip_special_tokens=True) for c in out.completion_ids]
        per_func = [rf(prompts=prompts_text, completions=completions_text, **reward_kwargs) for rf in reward_funcs]
        rewards = [sum(v) for v in zip(*per_func)]
        adv, reward_std = group_advantages(rewards)
        step_stats = {}
        vine_A = None
        if args.vine and env._vine_on:
            tv = time.time()
            idx, per_traj = {}, [[] for _ in range(G)]
            for t_, s_, snap in env._vine_log:
                if id(t_) not in idx:
                    idx[id(t_)] = len(idx)
                per_traj[idx[id(t_)]].append((snap, s_))
            starts, owner, cR = [], [], []
            for i in range(G):
                for k_, (snap, s_) in enumerate(per_traj[i]):
                    if snap is not None:
                        starts.append((snap, s_)); owner.append((i, k_))
            conts = vine_continue(env, starts, llm_lora, sp, tok, args.vine_k) if starts else []
            if conts:
                ckw = env._collect_reward_function_kwargs(conts)
                n_c = len(conts)
                crk = {k: [inputs[0][k]] * n_c for k in inputs[0] if k not in ("prompt", "completion")}
                crk.update({k: [kw[k] for kw in ckw] for k in ckw[0]})
                cper = [rf(prompts=[""] * n_c, completions=[""] * n_c, **crk) for rf in reward_funcs]
                cR = [sum(v) for v in zip(*cper)]
            V = {o: float(np.mean(cR[j * args.vine_k:(j + 1) * args.vine_k])) for j, o in enumerate(owner)}
            V0 = float(np.mean(rewards))
            vine_A, allA = [], []
            for i in range(G):
                n_i = len(per_traj[i])
                vals = [V0] + [V.get((i, k_), float("nan")) for k_ in range(n_i - 1)] + [rewards[i]]
                A_i = [vals[k_ + 1] - vals[k_] for k_ in range(n_i)]
                vine_A.append(A_i); allA += A_i
            rms = float(np.sqrt(np.nanmean(np.square(allA)))) if allA else 0.0
            vine_ema = rms if vine_ema is None else 0.9 * vine_ema + 0.1 * rms
            vine_scale = 1.0 / (vine_ema + 1e-4)
            step_stats = {"vine/turns": float(np.mean([len(x) for x in per_traj])), "vine/conts": len(conts), "vine/V0": V0,
                          "vine/V_snap": float(np.mean(list(V.values()))) if V else 0.0, "vine/rms": rms, "vine/ema": vine_ema,
                          "t_vine": round(time.time() - tv, 1)}
        if args.gigpo:
            gigpo_AS, gigpo_anchors, step_stats = gigpo_step_advantages(env._gigpo_log, G, rewards, args.gigpo_gamma)
        if args.official_context:
            p_ids = tok(prompts_text[0], add_special_tokens=False)["input_ids"][-cfg.training.max_prompt_length:]
        da_items = []
        for i in range(G):
            comp, cmask = list(out.completion_ids[i]), list(out.completion_mask[i])
            cmask = (cmask + [False] * len(comp))[:len(comp)]
            k = first_pad_cut(comp, pad_id)
            comp, cmask = comp[:k], cmask[:k]
            ctx = p_ids if args.official_context else list(out.initial_prompt_ids[i])
            a_i = adv[i]
            if vine_A is not None:                     # VinePPO: every token of turn k gets V(after k) - V(before k)
                spans = turn_spans(cmask)
                A_i = list(vine_A[i])
                if len(spans) == len(A_i) - 1 and len(A_i) >= 2:   # last generation empty (only a stripped end token,
                    A_i = A_i[:-2] + [A_i[-2] + A_i[-1]]           # episode invalid): merge it into the previous turn
                    step_stats["vine/merged_empty_last"] = step_stats.get("vine/merged_empty_last", 0) + 1
                if len(spans) == len(A_i) and not any(np.isnan(A_i)):
                    a_i = torch.zeros(len(comp))
                    for (s_, e_, _), a in zip(spans, A_i):
                        a_i[s_:e_] = a * vine_scale
                else:                                  # turn count mismatch (e.g. truncated): whole-episode R - V(start)
                    a_i = float((rewards[i] - step_stats["vine/V0"]) * vine_scale)
                    step_stats["vine/mismatch"] = step_stats.get("vine/mismatch", 0) + 1
                    full = list(out.completion_ids[i]); fm = list(out.completion_mask[i])
                    with open(run_dir / "vine_debug.jsonl", "a") as f_:
                        f_.write(json.dumps({"step": step, "i": i, "n_turns": len(vine_A[i]), "n_spans": len(spans),
                                             "n_spans_uncut": len(turn_spans((fm + [False] * len(full))[:len(full)])),
                                             "len_full": len(full), "len_cut": len(comp), "pad_id": pad_id,
                                             "invalid": out.reward_function_kwargs[i]["invalid"],
                                             "diagnosis": out.reward_function_kwargs[i]["diagnosis"], "A": vine_A[i],
                                             "text": tok.decode(full)[-1500:]}) + "\n")
            if args.gigpo:                             # GiGPO: every token of turn t gets A^E(i) + omega * A^S(i, t)
                spans = turn_spans(cmask)
                AS_i = list(gigpo_AS[i])
                if len(spans) == len(AS_i) - 1 and len(AS_i) >= 1:   # empty last generation: no tokens, drop its A^S
                    AS_i = AS_i[:-1]
                    step_stats["gigpo/dropped_empty_last"] = step_stats.get("gigpo/dropped_empty_last", 0) + 1
                if len(spans) == len(AS_i):
                    a_i = torch.zeros(len(comp))
                    for (s_, e_, _), x in zip(spans, AS_i):
                        a_i[s_:e_] = adv[i] + args.gigpo_omega * x
                else:                                  # turn count mismatch (e.g. truncated): episode advantage only
                    step_stats["gigpo/mismatch"] = step_stats.get("gigpo/mismatch", 0) + 1
                    with open(run_dir / "gigpo_debug.jsonl", "a") as f_:
                        f_.write(json.dumps({"step": step, "i": i, "n_turns": len(gigpo_AS[i]), "n_spans": len(spans),
                                             "len_cut": len(comp), "invalid": out.reward_function_kwargs[i]["invalid"],
                                             "anchors": [sorted(a) for a in gigpo_anchors[i]],
                                             "text": tok.decode(list(out.completion_ids[i]))[-1500:]}) + "\n")
            da_items.append((torch.tensor(ctx + comp), len(comp), torch.tensor(cmask, dtype=torch.float32), a_i))

        # ---- hypothesis agent SFT rows (official: sliced along the G-row group) ------------------------------
        ha_rows = [(list(p), list(l)) for p, l in zip(out.ha_prompt_ids, out.ha_label_ids)]

        # ---- confidence calibration group ----------------------------------------------------------------------
        cc_items, cc_rewards = [], []
        if len(out.ha_conf_cal_prompt_ids) > 0:
            cc_text = [tok.decode(c, skip_special_tokens=True) for c in out.ha_conf_cal_completion_ids]
            cc_rewards = conf_cal_reward(completions=cc_text, hypothesis=out.ha_hypothesis, label=inputs[0]["condition"])
            cc_adv, _ = group_advantages(cc_rewards)
            for p, c, a in zip(out.ha_conf_cal_prompt_ids, out.ha_conf_cal_completion_ids, cc_adv):
                c = list(c)[:first_pad_cut(list(c), pad_id)]
                cc_items.append((torch.tensor(list(p) + c), len(c), a))

        # ---- losses: n_mb mini-batches, scheduler stepped at the last one ------------------------------------
        model.train()
        phase_names, da_kls, cc_kls, sft_losses, loss_total = [], [], [], [], 0.0
        coef = 1.0 / (B * B * L)  # dr_grpo: mean over the B rows of (sum_t loss*mask) / (B * L)
        for mb in range(n_mb):
            if mb == n_mb - 1:
                weights, _lr = scheduler.step()
            rows = range(mb * B, (mb + 1) * B)
            phase_names.append("+".join(n for n, w in (("da", weights["da_loss_weight"]), ("ha_sft", weights["ha_sft_loss_weight"]),
                                                       ("ha_conf_cal", weights["ha_conf_cal_loss_weight"])) if w))
            if weights["da_loss_weight"]:
                for i in rows:
                    ids, n_keep, mask, a = da_items[i]
                    if n_keep == 0:
                        continue
                    ids, mask = ids.cuda(), mask.cuda()
                    if torch.is_tensor(a):
                        a = a.cuda()
                    with torch.no_grad(), model.disable_adapter():
                        ref = seq_logps(model, ids, n_keep)
                    lp = seq_logps(model, ids, n_keep)
                    kl = torch.exp(ref - lp) - (ref - lp) - 1
                    per_tok = -(torch.exp(lp - lp.detach()) * a - beta * kl)
                    loss = weights["da_loss_weight"] * coef * (per_tok * mask).sum()
                    loss.backward()
                    loss_total += loss.item()
                    da_kls.append(((kl * mask).sum() / mask.sum().clamp(min=1)).item())
            if weights["ha_sft_loss_weight"]:
                sl = ha_rows[mb * B:(mb + 1) * B]
                tot = sum(len(l) for _, l in sl)
                mb_loss = 0.0
                for p, l in sl:
                    ids = torch.tensor(p + l).cuda()
                    valid = torch.tensor([t != zero_id for t in l], dtype=torch.float32, device="cuda")
                    lp = seq_logps(model, ids, len(l))
                    ce = -(lp * valid).sum() / valid.sum()
                    loss = weights["ha_sft_loss_weight"] * ce * (len(l) / tot)
                    loss.backward()
                    mb_loss += loss.item()
                    loss_total += loss.item()
                if sl:
                    sft_losses.append(mb_loss)
            if weights["ha_conf_cal_loss_weight"] and cc_items:
                for ids, n_keep, a in cc_items[mb * B:(mb + 1) * B]:
                    if n_keep == 0:
                        continue
                    ids = ids.cuda()
                    with torch.no_grad(), model.disable_adapter():
                        ref = seq_logps(model, ids, n_keep)
                    lp = seq_logps(model, ids, n_keep)
                    kl = torch.exp(ref - lp) - (ref - lp) - 1
                    per_tok = -(torch.exp(lp - lp.detach()) * a - beta * kl)
                    loss = weights["ha_conf_cal_loss_weight"] * coef * per_tok.sum()
                    loss.backward()
                    loss_total += loss.item()
                    cc_kls.append(kl.mean().item())
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        llm_lora.lora_request = publish()

        # ---- logging ---------------------------------------------------------------------------------------
        diag = reward_kwargs["diagnosis"]
        hyp_pairs = [(h, c) for hs, cs in zip(out.ha_hypotheses_lists, out.ha_confidences_lists) for h, c in zip(hs, cs)]
        log = {
            "step": step, "phase": phase_names[0] if len(set(phase_names)) == 1 else ">".join(phase_names),
            "patient": int(item["patient_id"]), "label": item["condition"],
            "reward": sum(rewards) / G, "reward_std": reward_std,
            **{f"rewards/{rf.__name__}": sum(v) / G for rf, v in zip(reward_funcs, per_func)},
            "acc": sum(d == item["condition"] for d in diag) / G,
            "invalid": sum(reward_kwargs["invalid"]) / G,
            "n_tests": sum(len(t) for t in reward_kwargs["provided_tests"]) / G,
            "requests": sum(reward_kwargs["request_count"]) / G,
            "cost_usd": sum(sum(test_costs_usd.get(t, 0) for t in ts) for ts in reward_kwargs["provided_tests"]) / G,
            "completion_len": sum(m.sum().item() for _, _, m, _ in da_items) / G,
            "traj_tokens": sum(it[0].numel() for it in da_items) / G,
            "ha_prompts": len(ha_rows), "ha_acc": sum(h == item["condition"] for h, _ in hyp_pairs) / max(1, len(hyp_pairs)),
            "conf_mean": (lambda cs: sum(cs) / len(cs) if cs else None)([c for _, c in hyp_pairs if c is not None]),
            "loss": loss_total, "grad_norm": float(grad_norm),
            "t_rollout": round(t_roll, 1), "t_step": round(time.time() - t0, 1),
        }
        log.update(step_stats)
        if da_kls:
            log["kl"] = sum(da_kls) / len(da_kls)
        if sft_losses:
            log["loss/sft_ha"] = sum(sft_losses) / len(sft_losses)
        if cc_rewards:
            log["rewards/ha_conf_cal"] = sum(cc_rewards) / len(cc_rewards)
            log["conf_cal_unique"] = len(set(tuple(c) for c in out.ha_conf_cal_completion_ids))
        if cc_kls:
            log["kl_conf_cal"] = sum(cc_kls) / len(cc_kls)
        log_f.write(json.dumps(log) + "\n"); log_f.flush()
        print(f"[step {step}/{total_steps} {log['phase']}] " + " ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in log.items() if k not in ("step", "phase")), flush=True)
        if step % 20 == 1:
            samples_f.write(json.dumps({"step": step, "label": item["condition"], "diagnosis": diag[0],
                                        "hypotheses": out.ha_hypotheses_lists[0], "confidences": out.ha_confidences_lists[0],
                                        "trajectory": tok.decode(list(out.initial_prompt_ids[0])[-400:] + list(out.completion_ids[0]))}) + "\n")
            samples_f.flush()

        late = args.deadline and datetime.now().strftime("%Y-%m-%d %H:%M") >= args.deadline
        if step % args.save_every == 0 or step == total_steps or late:
            ck = run_dir / f"step-{step}"
            model.save_pretrained(ck)
            if step % args.val_every == 0 or step == total_steps or late:
                v = validate(step)
                json.dump(v, open(ck / "val.json", "w"), indent=1)
                log_f.write(json.dumps({"step": step, "val": v}) + "\n"); log_f.flush()
                print(f"[val step {step}] mean_class_acc={v['mean_class_acc']:.4f} acc={v['all/accuracy']:.4f} "
                      f"ha_acc={v['hypothesis_accuracy']:.4f} ece={v['ece']:.4f} cost={v['avg_diagnostic_cost']:.0f} "
                      f"invalid={v['invalid_fraction']:.3f} t={v['t_val']}s", flush=True)
                if best is None or v["mean_class_acc"] > best["mean_class_acc"]:  # selection: val mean class accuracy
                    best = {"step": step, "adapter": str(ck), **v}
                    json.dump(best, open(run_dir / "best.json", "w"), indent=1)
            torch.save({"step": step, "adapter": str(ck), "optimizer": opt.state_dict(),
                        "scheduler": {"current_step": scheduler.current_step, "current_phase_idx": scheduler.current_phase_idx,
                                      "steps_in_current_phase": scheduler.steps_in_current_phase},
                        "weights": weights, "env_rng": env._rng.getstate(), "lora_counter": lora_counter[0], "best": best, "vine_ema": vine_ema},
                       run_dir / "state.pt")
        if late:
            print(f"[deadline] {args.deadline} reached at step {step}; stopping", flush=True)
            break
    print(f"[done] best={best and best['step']} {run_dir}", flush=True)
    hard_exit(0)


if __name__ == "__main__":
    main()
