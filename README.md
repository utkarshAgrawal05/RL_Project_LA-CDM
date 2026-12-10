# LA-CDM with step-level credit assignment: GiGPO and VinePPO

This repository reproduces **LA-CDM** (Bani-Harouni et al., *Language Agents for Hypothesis-Driven Clinical Decision
Making with Reinforcement Learning*, ICLR 2026, [arXiv:2506.13474](https://arxiv.org/abs/2506.13474)) on
MIMIC-IV-Ext-CDM, then replaces its outcome-only GRPO update for the decision agent with two step-level
credit-assignment methods: **GiGPO** and **VinePPO**.

LA-CDM trains one Qwen2.5-7B-Instruct model, with a shared LoRA adapter, in two roles:
- the **hypothesis agent (HA)** states the most likely diagnosis and a confidence after each new piece of evidence;
- the **decision agent (DA)** reads the evidence and the HA's hypothesis, then either orders one of 12 tests or ends
  the episode with a diagnosis (appendicitis, cholecystitis, diverticulitis or pancreatitis).

The reward combines diagnostic correctness, output format, and the cost of the tests ordered.

## Results

Test split (240 patients), one rollout per patient at temperature 1.0, mean ± SD over 5 evaluation seeds. Each
method was trained once, and its checkpoint was chosen by validation mean class accuracy. Missing and invalid
diagnoses count as wrong.

Each method is scored twice on the **same** rollouts, with the same tests, stopping points and cost:
- **DA answer**: the decision agent's final diagnosis, which is LA-CDM's protocol.
- **HA answer**: the hypothesis agent's last hypothesis at the point the DA stops (see
  [Final answer from the hypothesis agent](#final-answer-from-the-hypothesis-agent)).

| Method | Final answer | Mean class acc. | Micro F1 | Macro F1 | Test cost | Tests / patient | Invalid |
|---|---|---:|---:|---:|---:|---:|---:|
| Published LA-CDM (paper, Table 1) | DA | 81.3 | 84.1 | 81.3 | $1,295.61 | – | – |
| LA-CDM reproduction (GRPO) | DA | 83.45 ± 1.52 | 86.61 | 83.89 | $1,232.87 | 1.21 | 3.3% |
| | HA | **87.82 ± 1.24** | 89.39 | 87.04 | $1,232.87 | 1.21 | 0.5% |
| GiGPO | DA | 82.81 ± 2.48 | 85.71 | 83.79 | **$1,019.01** | **0.87** | 2.8% |
| | HA | 84.98 ± 2.37 | 86.77 | 85.04 | **$1,019.01** | **0.87** | 0.3% |
| VinePPO | DA | 84.59 ± 0.97 | 87.15 | 84.56 | $1,170.12 | 1.12 | 2.3% |
| | HA | 87.10 ± 1.04 | 88.88 | 86.61 | $1,170.12 | 1.12 | 0.7% |

Per-class recall, standard deviations of every metric, and per-seed metrics are in
[reference_results/](reference_results/): one folder per row, each with `summary.json` and `metrics_seed{0..4}.json`.

**Key findings:**
- The reproduction matches the paper: mean class accuracy 83.45 vs 81.3 at a slightly lower cost.
- **GiGPO** keeps GRPO's accuracy within noise and lowers test cost by 17%, from $1,233 to $1,019, with 0.87 tests
  per patient instead of 1.21.
- **VinePPO** has the best DA accuracy (84.59, with the smallest seed-to-seed spread) and lowers cost by 5%.
- Taking the final answer from the hypothesis agent adds 2–4 points for every method at no extra cost.
- With one training run per method, the accuracy differences between methods are not statistically significant;
  the cost differences are larger than the seed-to-seed spread.

### Training curves

| | |
|---|---|
| ![GRPO vs GiGPO validation during training](figures/grpo_vs_gigpo_validation_training.png) | ![GRPO vs GiGPO cost-accuracy](figures/grpo_vs_gigpo_cost_accuracy_tradeoff.png) |
| ![GRPO vs VinePPO validation during training](figures/grpo_vs_vineppo_validation_training.png) | ![GRPO vs VinePPO cost-accuracy](figures/grpo_vs_vineppo_cost_accuracy_tradeoff.png) |

The figures in [figures/](figures/) show:
- validation mean class accuracy and cost over training, GRPO vs each method;
- the cost–accuracy trade-off of the checkpoints.

## How we got here

### 1. Reproducing LA-CDM

We ported the official LA-CDM trainer to a current software stack, keeping:
- the official environment, prompts, reward functions and Hydra configs, unmodified;
- the official training schedule (see [Reproduction details](#reproduction-details)).

The validation-selected checkpoint reaches 83.45% mean class accuracy at $1,233 per patient, against the paper's
81.3% at $1,296.

### 2. Failure analysis: the reward is sparse and only arrives at the end

GRPO gives every DA turn in a rollout the same advantage: the episode reward, normalised across the 8 rollouts of
the same patient. A rollout that orders an informative ultrasound and one that orders an uninformative test get
identical credit for those decisions if they end with the same diagnosis. Intermediate test-ordering decisions are
never rewarded or penalised on their own.

The sparsity shows up directly in the training log. In the first 2,000 training steps:
- 391 of 693 GRPO updates in the DA phase (56%) had **identical** diagnosis-correctness rewards across all
  8 rollouts, so the diagnosis term gave no learning signal;
- in 13 of 693, the whole return had zero variance, so the update did nothing.

The analysis of the saved test trajectories also showed that the hypothesis agent's last hypothesis was more
often correct than the decision agent's answer. With GRPO, the DA gave a valid wrong answer while the HA's final
hypothesis was right in 32 episodes, and corrected the HA in only 16.

### 3. Step-level credit: GiGPO

**GiGPO** (Group-in-Group Policy Optimization; Feng et al., 2025, [arXiv:2505.10978](https://arxiv.org/abs/2505.10978))
keeps GRPO's episode-level advantage and adds a step-level advantage. It groups DA turns that start from the same
state across the 8 rollouts of a patient and compares what happened after each, so it costs no extra rollouts.

Our adaptation to LA-CDM:
- **Anchor state** = the set of tests already obtained for the patient, ignoring order. For example, every turn
  taken after "CBC + abdominal ultrasound" forms one group, whatever order those tests came in.
- **Step return**: for rollout *i* at DA turn *t* (of *nᵢ* turns), the step return is *γ^(nᵢ−1−t) · Rᵢ*, where
  *Rᵢ* is the original LA-CDM episode reward and γ = 0.95.
- **Step advantage A^S**: the step return, standardised within its anchor group. A turn whose group has no other
  member gets A^S = 0.
- **DA token advantage** = *A^E + ω · A^S*, with ω = 1, where *A^E* is GRPO's episode advantage.
- **Everything else is LA-CDM's**: loss, KL, learning rate, rewards and phase schedule are unchanged.

The discount makes a correct diagnosis reached with fewer tests worth more, which is why GiGPO learns to order fewer
tests.

### 4. Monte-Carlo credit: VinePPO

**VinePPO** (Kazemnejad et al., 2024, [arXiv:2410.01679](https://arxiv.org/abs/2410.01679)) estimates the value of
each intermediate state directly. For every DA turn, it rolls out *K* = 8 continuations of the current policy from
the state just before that turn, and takes the turn's advantage as *V(after) − V(before)*. The last turn gets
*R − V(before)*.

Each turn's advantage is applied to all of its tokens and scaled by an EMA (0.9) of the per-step RMS advantage.
Everything else is LA-CDM's. VinePPO gives the most precise per-turn credit, but it is far more expensive than
GiGPO: about 8× more generation per step.

### Final answer from the hypothesis agent

In the GiGPO and VinePPO pipelines, the DA still decides which tests to order and when to stop. The final
diagnosis is the **HA's last hypothesis at that stopping point** instead of the DA's written answer. The DA's
answer is still saved and reported.

[eval_common.sh](eval_common.sh) does this in two steps:
1. Run the official evaluation and save every trajectory.
2. Re-score the **same** trajectories with `--final-diagnosis ha`. The tests, stopping points and cost are
   identical, so the difference measures only the change of final answer.

We first saw this effect on test trajectories during the failure analysis. We then confirmed it on the validation
split with new rollouts (2 seeds × 240 patients, mean class accuracy):

| Method | DA answer | HA answer |
|---|---:|---:|
| GRPO | 85.3 | 86.9 |
| GiGPO | 81.8 | 83.2 |
| VinePPO | 84.4 | 85.8 |

## Repository layout

```
setup.sh                    clone upstream LA-CDM at a pinned commit, apply patches/, copy overlay/  ->  ./LA-CDM/
env.sh                      common environment (model ids, Python); sourced by every script
requirements.txt            exact package versions used for all results
patches/                    small patches to upstream files (see "Reproduction details")
overlay/src/
  train_b200.py             trainer: LA-CDM (GRPO), --gigpo, --vine
  b200_common.py            config loading, environment, vLLM helpers, evaluation and scoring
  evaluate_b200.py          test/val evaluation (official protocol), --save-text, --final-diagnosis, --replay-from
  analyze_failures.py       failure analysis of the three test evaluations
overlay/scripts/
  convert_physionet.py      PhysioNet CSVs -> per-condition files (re-implementation of the MIMIC-CDM converter)
  clean_summaries.py        removes stray braces from the LLM summaries (the environment calls str.format)
data_prep/                  data pipeline: prepare_data.sh, make_summaries.py
lacdm_grpo/                 train.sh, eval.sh   (paper reproduction)
gigpo/                      train.sh, eval.sh
vineppo/                    train.sh, eval.sh
eval_common.sh              shared evaluation (DA answer + HA answer on the same rollouts)
failure_analysis.sh         failure analysis report
figures/                    training curves
reference_results/          our test metrics (no patient data)
```

The upstream code is **not** redistributed: [dharouni/LA-CDM](https://github.com/dharouni/LA-CDM) has no licence
file. `setup.sh` clones it at commit `3f435a10f569c3255172c1ef8fe7880c6edb7fee`, and this repository contains only
our own files and patches.

## Setup

Hardware:
- Training: one GPU with about 95 GB of free memory. Training runs vLLM and the trainer on the same GPU; we used
  NVIDIA B200 and H200.
- Data preparation (Mixtral-8x7B summaries): about 100 GB of GPU memory.

Software: Python 3.12, CUDA 12.x.

```bash
git clone https://github.com/utkarshAgrawal05/RL_Project_LA-CDM.git
cd RL_Project_LA-CDM
pip install -r requirements.txt   # see the note in requirements.txt about the vLLM CUDA 12.9 wheel
bash setup.sh                     # creates ./LA-CDM (upstream + patches + our files) and data/ runs/ results/ logs/
```

Models are downloaded from Hugging Face on first use: `Qwen/Qwen2.5-7B-Instruct`, and
`mistralai/Mixtral-8x7B-Instruct-v0.1` for data preparation only. To use local copies, set `LACDM_MODEL` and
`SUMMARY_MODEL`, either in [env.sh](env.sh) or in your shell.

## Data

MIMIC-IV-Ext-CDM v1.1 is credentialed-access data on PhysioNet and is **not** included here. After obtaining access,
download and extract it, then run:

```bash
bash data_prep/prepare_data.sh /path/to/mimic-iv-ext-cdm-1.1
```

This runs four steps:
1. Converts the PhysioNet CSVs to per-condition records.
2. Makes a stratified 80/10/10 split with seed 269 (1,920 / 240 / 240 patients).
3. Writes Mixtral-8x7B-Instruct summaries of every patient history, using the paper's prompt (Appendix C),
   T = 1.0 and at most 512 new tokens.
4. Cleans the summaries.

The code expects these files:

```
data/train.csv  data/val.csv  data/test.csv     (with a "Patient History Summary" column)
data/lab_test_mapping.csv
```

If you already have these four files from your own LA-CDM data preparation, place them in `data/` and skip this step.

> The summaries are sampled at T = 1.0, so a fresh data preparation gives slightly different summaries from ours. Expect
> small differences from the numbers above.

## Training

Each command trains one method, validates every 100 steps (240 patients × 8 rollouts, T 0.9), saves a checkpoint
every 100 steps, and writes the checkpoint with the best validation mean class accuracy to `runs/<run>/best.json`.

```bash
bash lacdm_grpo/train.sh   > logs/lacdm_grpo.log 2>&1   # LA-CDM reproduction, 2 epochs = 3,840 steps
bash gigpo/train.sh        > logs/gigpo.log 2>&1        # GiGPO, 2,000 steps
bash vineppo/train.sh      > logs/vineppo.log 2>&1      # VinePPO (K = 8), 2,000 steps
```

How the runs ended:
- In our runs, the selected checkpoints were step 2,000 (GRPO), step 1,700 (GiGPO) and step 2,000 (VinePPO).
- GiGPO took about 5 hours of training on one H200. VinePPO takes several times longer per step because of the
  Monte-Carlo continuations.

Runs can be resumed. To resume, add `--resume`, which restarts from `runs/<run>/state.pt`. Extra arguments are passed
to [train_b200.py](overlay/src/train_b200.py): for example, `--deadline "YYYY-mm-dd HH:MM"` saves a checkpoint and
stops before a time limit. Hydra overrides for the official configs can be appended as well.

## Evaluation

```bash
bash lacdm_grpo/eval.sh
bash gigpo/eval.sh
bash vineppo/eval.sh
```

Each script:
1. Evaluates the best checkpoint on the test split with the official protocol: 1 rollout per patient, T = 1.0,
   seeds 0–4.
2. Scores the run twice:
   - `results/test/<run>/` — DA answer;
   - `results/test/<run>_ha/` — HA answer, on the same rollouts.

Each results folder contains `summary.json` (mean ± SD over seeds), `metrics_seed*.json`, and
`trajectories_seed*.jsonl`. The trajectory files hold the full text of every episode, so they contain patient data
and must not be shared. `results/` is git-ignored.

For example, to evaluate any checkpoint directly:

```bash
source env.sh
python src/evaluate_b200.py --name my_eval --adapter /abs/path/to/runs/gigpo/step-1700 --seeds 0 1 2 3 4 --save-text
python src/evaluate_b200.py --name my_eval_ha --replay-from "$REPO/results/test/my_eval" --final-diagnosis ha
```

### Failure analysis

```bash
bash failure_analysis.sh      # after the three eval.sh runs -> results/analysis/lacdm_failures/report.txt
```

The report covers, for each method:
- the confusion matrix and per-class recall;
- the error type: the DA followed a wrong HA, overrode a correct HA, or both were wrong;
- where the DA and HA disagree, and accuracy by the HA's final confidence;
- tests ordered per disease, and invalid outputs.

## Reproduction details

Changes from the official code and how we ran it:
- **Trainer.** The official trainer (`CDMGRPOTrainer`, trl 0.15.2) is re-implemented in
  [train_b200.py](overlay/src/train_b200.py) on vLLM 0.26 and transformers 5, which our GPUs required. It keeps:
  - one patient × 8 rollouts per step, the `RepeatRandomSampler` order (seed 269), rollout temperature 0.9 and
    256 tokens per turn;
  - mini-batches of 2, and the `LossScheduler` cycle (DA-GRPO → HA-SFT → confidence-GRPO, 100 steps each);
  - the dr_grpo loss with k3 KL (β 0.04), AdamW lr 1e-5, and LoRA r 8 / α 16 / dropout 0.1 on all projections.
- **Rollout context fix.** The policy-gradient pass sees the exact first prompt each rollout was sampled from. The
  official code computed the loss on the prompt **before** the first hypothesis was filled in, and truncated it to
  1,024 tokens. `--official-context` restores the official behaviour.
  [environment_initial_prompt_ids.patch](patches/environment_initial_prompt_ids.patch) adds the field this needs.
- **No quantisation.** The base model is kept in bf16.
- **Data preparation.**
  - [create_data_with_summaries.patch](patches/create_data_with_summaries.patch) batches the summaries through
    vLLM, with the same prompt and sampling parameters.
  - [split_dataset.patch](patches/split_dataset.patch) makes the split script work on the converted PhysioNet
    files.
  - `convert_physionet.py` re-implements the converter of the MIMIC-CDM dataset repository.
- **Evaluation.**
  - The official evaluation protocol is used.
  - Missing and invalid diagnoses count as wrong; the paper's handling of them could not be confirmed.
  - Test cost uses the official per-test prices.

## Limitations

- **One training run per method.** The ± values reflect evaluation seeds only, not training variance.
- **The HA readout was chosen after looking at test.** It was first noticed on test trajectories and then
  confirmed on validation, as shown above. The DA-answer rows are free of this choice.
- **Reproducing exactly needs our summaries.** Our summaries are sampled at T = 1.0 and cannot be redistributed,
  so exact numbers depend on regenerating them.
- **Pancreatitis remains the weakest class** (recall 69–78%). It is mostly confused with cholecystitis, and lipase
  is not among the 12 tests the environment offers.

## Citations

```bibtex
@inproceedings{baniharouni2026lacdm,
  title     = {Language Agents for Hypothesis-Driven Clinical Decision Making with Reinforcement Learning},
  author    = {Bani-Harouni, David and others},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  note      = {arXiv:2506.13474}
}
@article{feng2025gigpo,
  title   = {Group-in-Group Policy Optimization for LLM Agent Training},
  author  = {Feng, Lang and others},
  journal = {arXiv preprint arXiv:2505.10978},
  year    = {2025}
}
@article{kazemnejad2024vineppo,
  title   = {VinePPO: Unlocking RL Potential For LLM Reasoning Through Refined Credit Assignment},
  author  = {Kazemnejad, Amirhossein and others},
  journal = {arXiv preprint arXiv:2410.01679},
  year    = {2024}
}
@article{hager2024mimiccdm,
  title   = {Evaluation and mitigation of the limitations of large language models in clinical decision-making},
  author  = {Hager, Paul and others},
  journal = {Nature Medicine},
  year    = {2024}
}
```

Upstream code: [dharouni/LA-CDM](https://github.com/dharouni/LA-CDM). Dataset: MIMIC-IV-Ext-CDM on PhysioNet.
