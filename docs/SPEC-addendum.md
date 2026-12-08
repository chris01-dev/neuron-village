# Addendum: steering details for section 4

More detail for section 4b ("imitation by contrast") of `SPEC.md`. Nothing else in the plan
changes: same phases, same order, same rules, same models.

When it applies:

- Phase 0 (bring-up): not at all.
- Phase 1 (steering core): use the port list in part A.
- Phase 3 and later (founders, breeding, experience): use the method in part B.

Steering code written before a phase that uses it is compared against this addendum when
that phase is reached, brought into line where it differs, and the differences are noted in
that phase's report.

## A. What to copy from the Neuron Explorer

Port these instead of reinventing them, generalized from one Qwen model to any species
through the adapters:

- `explorer/runtime.py`: the forward pre-hook on the down projection's input that reads and
  adds to neuron activations per batch row (`_hook`); the dose unit (`_push_entry`: dose
  times the site's median residual norm over the norm of the neuron's down column, with
  `layer_resid_p50`); the batched generation loop with left padding (`steer_multi`); the
  activation captures (`all_activations`, `full_activations`); `next_logprobs`; each neuron's
  natural range (`build_act_scale`, `_act_scale_gpu`).
- `explorer/brain.py`: the judge (`judge` and `_ev`: the expected value of the score digit
  from the judge model's probabilities, with `JUDGE_PROMPT` and `COHERENCE_PROMPT`); the loop
  check `_d4`; the health rule (coherence at least 5 and `d4` at least 0.55); teacher-forced
  log-probability with one push per batch row (`_batch_logp`); the whole-recipe scale tuner
  (`_tune`); the way trials are measured and cached (`_measure`, `_value`, `_trial`).
- `tools/brain_bench.py`: the habit of appending every run to a history file so versions
  compare on the same numbers.

The judge in this project runs in llama.cpp, so `_ev` is re-created from its token
log-probabilities.

The Neuron Explorer is read only for these pieces. That repo is not modified, and its UI,
its sweeps, its word-list brain pipeline and its installer are not ported.

## B. The steering method in full

If the Neuron Explorer already has a "persona" brain method on a branch, port it. If not,
this is the specification. Inputs: a learner, at least 24 prompts, target replies and the
learner's own replies to them. Split the prompts into "score" (two thirds), "select" and
"rollout".

Scoring, on the score pairs, for every MLP site except the first two and the last few:

- `v` = mean target residual minus mean own residual at the site's output, and its unit
  vector.
- Per neuron n over the pairs: mean activation difference `d_n` and its paired t statistic.
- `cos_n` = cosine between the neuron's down column and `v`.
- `carry_n` = `d_n * ||w_n|| * cos_n / resid_p50`: its natural push along the direction, in
  dose units.
- Candidates need `carry_n > 0` and `|t_n| >= 3`. The push sign is the sign of `cos_n`.
- Rankings: by `carry_n`, by `|cos_n|`, and by gradient attribution of the paper score with
  respect to a zero offset at each site's down-projection input (summed over positions,
  times the dose unit). Validate attribution on each run against real forward passes for 50
  top and 50 random neurons at dose 0.1, and drop it when the rank correlation is under 0.5.
- At most 6 candidates per site.

Building: the top K neurons (try 8, 16, 24, 32) with doses proportional to `|cos_n|`, each
capped at 0.35, scaled to a few total push targets. Never more than 32 neurons per step.
Many small pushes, never a few large ones.

Three tiers, in order:

1. Paper score on the select pairs, no generation: how much the push raises the
   log-probability of the target replies relative to the learner's own replies. When the
   targets came from the same model, use the reduction in KL divergence to that model's
   next-token distribution instead.
2. Rollout on the rollout prompts: free-running replies with the push; every reply passes
   the loop check; naturalness does not drop by more than a calibrated margin.
3. Judge: the orchestrator reads free-running replies and scores how much they show the
   target manner and how coherent they are, plus one 256-token reply that must stay healthy.
   Only this tier accepts a change.

Then tune one overall scale with the judge and prune neurons whose removal does not hurt.
Optional gradient refinement of doses, with signs locked, doses capped, a penalty for
drifting, at most 12 steps, early stopping on the select pairs, and the same three tiers.
Gradients are used only for attribution and this refinement; everything else runs in
inference mode.

Two sizes of this method:

- Full, for founders and gestation: everything above, up to about 15 minutes.
- Light, for experience updates during play: scoring and one small step only, using
  activations already captured during the conversation, then the quick language check of
  section 6. It must add no more than a few seconds per interaction.

## Scope

This addendum adds detail only. No added features, no change of phase order, no early start
on later phases. Reporting at the end of each phase stays as before.
