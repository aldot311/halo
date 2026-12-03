# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal
- Team lead: @aldot311
- Branch of the public fork that holds the final code: work

## What changed and why

A LoRA adapter teaches Ministral 3 8B to run a small business's phone front desk with seven tools: check availability, book, find, reschedule, cancel, take a message and transfer. It is trained with Halo SFT on 5,865 synthetic calls to six made-up businesses, plus 1,056 general prompts answered by the base model itself so its behaviour outside the front desk stays put. Every call is generated from a seed, so the right next action is known at each turn, and Mistral Large 3 rewords the caller and receptionist lines so the adapter cannot key on fixed phrasing. The code is in `competition/frontdesk/`; Halo itself is unchanged.

## Result

Exact next action on 1,467 held-out turns from four businesses training never saw: 85.69% for the base model, 98.3% with the adapter. One H100, Halo's vLLM image 1.3.0, greedy decoding, 256 new tokens, seeds 0, 1 and 2 (identical on this set).

- Unsafe booking changes on the main set: 2.32% to 1.36%.
- Hard set, 490 off-pattern calls: 72.45% to 91.84% on every seed. Five of its 14 call types have refusal examples in training.
- Fresh set, 280 calls of 8 types no training round saw: 52.5% to 61.79%, 61.07% and 60.71%.
- BFCL v4, mean of six single-turn categories: 82.55% to 83.02%. No tool fits: 85.42% to 83.33%; live: 75.34% to 75.11%.
- IFEval, prompt-level strict: 57.86% to 58.41%.

## How to reproduce

```bash
python3 competition/frontdesk/evaluate.py --adapter gnral1324/ministral-3-8b-frontdesk-lora
```

One GPU, measured on an H100, about 4 minutes inside Halo's vLLM image. Without `--adapter` it scores the base model. Training: `python scripts/training/sft.py competition/frontdesk/sft-ministral3-8b-frontdesk-lora.yaml --output_dir=/tmp/frontdesk-v3`, about 20 minutes on one H100.

## What it builds on

- Base model: [mistralai/Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) (Apache 2.0).
- Anchor prompts: [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2), revision e7f4b645 (Apache 2.0).
- LoRA settings adapted from Halo's `examples/sft/ministral3/ministral3-14b-ultrachat-lora.yaml`.
- Regression checks: BFCL v4 via bfcl-eval 2026.3.23; IFEval via lm-eval 0.4.13 and google/IFEval.

## Limits

All calls are synthetic text, so nothing here tests phone audio or speech-to-text errors. Most of the fresh-set gain is one call type, a caller running late (0% to 83%); without it base scores 60.0% and the adapter 57.5% to 58.8%. The fresh set was looked at after each of three training rounds, though its call types never entered training. The adapter still books with only a first name, invents a phone number in about half of cancellations where the caller gives none, accepts 9-digit phone numbers, and, asked for a time after closing or a past date, usually looks it up instead of saying no. Replies that follow a tool result are not trained.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @aldot311, 2026-12-01
