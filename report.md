---
title: Homework 4 -- Grade 5 Math Problems in Ukrainian
author: Anastasiia Yablunovska
course: Artificial Intelligence · UCU
---

## Methodology

**Data and validation.** `train.csv` (1526 problems, 29 skills) was split once, with seed 42, into a training part (1220) and a validation part (306, 20% of each skill). The six problems used as few-shot examples are left out of validation. Every number below comes from this single split with greedy decoding, so all configurations are compared on exactly the same problems.

**Answer normalization.** One parser takes the number from a model output. It prefers the text after "Відповідь", and otherwise takes the last number in the output. It handles `\frac{a}{b}`, decimal commas, thousands separators and the Unicode minus. The value is stored as a `Fraction` and then written in the competition format: an integer, a decimal if the statement uses a decimal comma, or an irreducible fraction otherwise. This formatter reproduces 100% of the `train.csv` answers, so formatting does not cost any accuracy.

**Prompting strategies** (prompts in Ukrainian, Gemma 3 chat template):

1. **Zero-shot**: give only the final answer as `Відповідь: <число>` (48 new tokens).
2. **Chain-of-thought (CoT)**: reason step by step, then put the answer on the last line (640 tokens).
3. **Few-shot tool use (program-of-thought)**: the model writes Python that stores the result in `answer`. Six worked examples from `train.csv` show the format. The prompt tells the model to use `Fraction` for fractions and decimals and to round with integer division. The code runs under a 5-second timeout and the value of `answer` is used (384 tokens).

Both **Gemma-3-4B-IT** (`unsloth/gemma-3-4b-it`) and **MamayLM-4B** (`INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`) were run with all three strategies on a Kaggle T4. Unsloth loads them in 16-bit (it falls back to fp32 because Gemma 3 is unstable in fp16).

**Fine-tuning.** The best prompting configuration, MamayLM + tool use, generated solutions for the 1220 training problems: 2 samples per problem at temperature 0.8. Only programs whose executed answer matched the gold answer were kept (rejection sampling). This gave **1463 examples covering 1081 of the 1220 problems**. MamayLM was then fine-tuned with **LoRA SFT** (Unsloth, r=16, α=16, dropout 0, attention and MLP modules of the language layers, 1 epoch, lr 2e-4 with linear decay, effective batch 16, `adamw_8bit`). Loss was computed only on the model's response. The training prompt keeps the tool instruction but drops the few-shot examples, so the fine-tuned model also runs with shorter prompts. The training loss fell from 0.30 to about 0.07. The adapter was published on Hugging Face.

## Results

| Strategy | Gemma-3-4B | MamayLM-4B | Unparseable / failed code (Gemma / Mamay) |
|---|---|---|---|
| Zero-shot | 0.699 | 0.725 | 0% / 0% |
| Chain-of-thought | 0.827 | 0.843 | 0% / 0% |
| Few-shot tool use | 0.833 | **0.863** | 6.9% / 4.2% |
| **Tool use + LoRA SFT (MamayLM)** | — | **0.984** | 0% on test |

MamayLM is better than Gemma with every strategy, by 1.6 to 2.9 points. Reasoning matters most: going from zero-shot to CoT adds about 12 points. Tool use adds a little more on top of CoT, even though 4 to 7% of the programs crash. **Fine-tuning raises validation accuracy from 0.863 to 0.984** (42 errors down to 5) with the same split and strategy. On the test set every generated program produced an answer.

**Accuracy by skill** (full table in the [appendix](#appendix-accuracy-by-skill)). Most strategies solve geometry (perimeter, area, volume), simple word problems and multi-digit addition perfectly. The hardest skills differ by strategy:

- **Zero-shot** fails on multi-step problems: WORD-2 (0.08 for Mamay), ordering numbers N-ORDER (0.08), averages, time units.
- **CoT** fixes these, but it makes arithmetic slips on long column operations (N-ADD-MULTI 0.50, N-MUL-MULTI 0.50 for Mamay) and on decimal subtraction (D-SUB 0.50 for Gemma).
- **Tool use** gets all the arithmetic right because Python does it, but it breaks on number-theory and decimal skills: N-GCD 0.00, D-MUL10 0.08, N-LCM 0.22, F-REDUCE 0.46 (Mamay).

**Error analysis.** Wrong answers were matched against the `typical_errors` column of each problem. Most errors do not match any listed typical error: from 43% of the errors for Gemma tool use up to 95% for Mamay zero-shot. For CoT the most common typical errors are reading tenths as hundredths (`tenths_as_hundredths`) and giving the GCD where the LCM was asked (`gcd_instead`). For tool use, the product of the two numbers as the LCM (`product`) is the most frequent. Reading the outputs of the best prompting configuration showed three systematic failures:

1. **Outdated API**: `from fractions import gcd`. The function was removed in Python 3.9, so the program crashes. This alone is the reason for the 0.00 on N-GCD and a large share of the "no answer" cases.
2. **Floats inside `Fraction`**: `Fraction(234.9) * 100` gives `23490.0000000000005…` instead of `23490`. The prompt explicitly asked for `Fraction("234.9")`, but the model ignored this. This causes the D-MUL10 failures.
3. **Wrong formula**: for "the largest number by which a fraction can be reduced" the model writes `numerator // denominator` instead of the GCD. For the LCM it writes `a * b`.

The self-generated SFT data contains only programs that ran and gave the right answer, so fine-tuning effectively removes these patterns. N-GCD goes from 0.00 to 1.00, D-MUL10 from 0.08 to 0.92, N-LCM from 0.22 to 1.00 and N-ROUND from 0.58 to 1.00. The only regressions are one problem each in U-MASS and P-PCT.

**Attempts that did not help.**

- Zero-shot answering was clearly the weakest strategy for both models: about 0.70 against 0.83–0.86.
- CoT was better than tool use on 9 skills for Gemma and 7 for Mamay, mostly GCD/LCM, fraction reduction and decimal ×10ⁿ, but it lost overall because of its arithmetic slips.
- Prompt instructions alone ("use `Fraction("2.5")`", "round with integer division") did not stop the float and `round` mistakes. Only fine-tuning on correct programs fixed them.
- Rejection sampling with 2 samples left 139 training problems without any correct solution, so the hardest problems are under-represented in the SFT data.

## Final model and how to run it

**Final model:** MamayLM-Gemma-3-4B-IT-v1.0 + LoRA adapter, tool-use prompt without few-shot examples. Accuracy: 0.984 on validation, 0.970 on the public and 0.965 on the private Kaggle leaderboard.
**Hugging Face:** [awirty/mamay-4b-ua-school-math-lora](https://huggingface.co/awirty/mamay-4b-ua-school-math-lora)

**Reproducing everything:** open `hw4_ukrainian_math.ipynb` on Kaggle with a T4 GPU. Attach the competition data, add `HF_TOKEN` as a Kaggle secret and choose *Run all*. The notebook evaluates both models with all three strategies, builds the SFT data, trains and uploads the adapter, and writes `submission_*.csv` to `/kaggle/working`.

**Running only the final model:**

```python
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template
model, proc = FastModel.from_pretrained("awirty/mamay-4b-ua-school-math-lora", max_seq_length=2048, load_in_4bit=False)
tok = get_chat_template(getattr(proc, "tokenizer", proc), chat_template="gemma-3")
# user message = TOOL instruction + "\n\nЗадача: <statement>"; greedy decoding, 384 new tokens;
# run the ```python block and read the `answer` variable (run_code / to_canonical in the notebook)
```

## Kaggle submissions

| Submission | Validation | Public | Private |
|---|---|---|---|
| `submission_gemma_tool.csv` (Gemma, few-shot tool use) | 0.833 | 0.82490 | 0.83874 |
| `submission_mamay_tool.csv` (MamayLM, few-shot tool use) | 0.863 | 0.86516 | 0.85519 |
| **`submission_mamay_tool_lora.csv`** (MamayLM + LoRA SFT, tool use) | **0.984** | **0.97003** | **0.96470** |

The leaderboard scores follow the validation ranking and stay within about 2 points of the validation numbers for both prompting submissions. The fine-tuned model loses about 1.5–2 points from validation to test. It still improves on the best prompting result by about 11 points on both the public and the private leaderboard. This means the gain from fine-tuning holds on test problems that were never part of `train.csv`.

The two submissions selected as final:

1. `submission_mamay_tool_lora.csv`: MamayLM + LoRA SFT, tool use. It is the best on validation, public and private.
2. `submission_mamay_tool.csv`: the best prompting-only configuration, MamayLM + few-shot tool use. It is a fallback in case the fine-tuned model overfits to the training distribution.

## Third-party code and ideas

- [Unsloth](https://github.com/unslothai/unsloth): model loading, `FastModel.get_peft_model` and `train_on_responses_only`, following the Unsloth Gemma 3 fine-tuning notebook.
- [TRL](https://github.com/huggingface/trl) `SFTTrainer`, [PEFT](https://github.com/huggingface/peft) / LoRA (Hu et al., 2021), Hugging Face `datasets` and `huggingface_hub`.
- Models: [Gemma 3](https://huggingface.co/google/gemma-3-4b-it) (Google) and [MamayLM](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0) (INSAIT).
- Ideas: chain-of-thought prompting (Wei et al., 2022); program-aided reasoning, PAL / Program-of-Thoughts (Gao et al., 2022; Chen et al., 2022); self-generated, answer-filtered training data in the style of STaR / rejection-sampling fine-tuning (Zelikman et al., 2022).

## Appendix: accuracy by skill

Validation accuracy per skill (306 problems; ZS = zero-shot, Tool = few-shot tool use). Skills are sorted from hardest to easiest by mean accuracy over the six prompting configurations.

| Skill | Gemma ZS | Gemma CoT | Gemma Tool | Mamay ZS | Mamay CoT | Mamay Tool | Mamay Tool + LoRA |
|---|---|---|---|---|---|---|---|
| N-LCM | 0.56 | 0.33 | 0.00 | 0.78 | 0.56 | 0.22 | 1.00 |
| F-REDUCE | 0.09 | 0.82 | 0.36 | 0.55 | 0.73 | 0.46 | 0.82 |
| N-ROUND | 0.42 | 0.67 | 0.33 | 0.92 | 0.42 | 0.58 | 1.00 |
| N-GCD | 0.70 | 0.80 | 0.90 | 0.90 | 0.70 | 0.00 | 1.00 |
| WORD-2 | 0.33 | 1.00 | 0.83 | 0.08 | 1.00 | 1.00 | 1.00 |
| D-MUL10 | 1.00 | 0.83 | 0.50 | 1.00 | 0.92 | 0.08 | 0.92 |
| N-ORDER | 0.25 | 1.00 | 1.00 | 0.08 | 1.00 | 1.00 | 1.00 |
| N-DIVREM | 0.83 | 0.50 | 0.58 | 0.67 | 0.92 | 1.00 | 1.00 |
| N-DIVTEST | 0.42 | 0.75 | 1.00 | 0.42 | 1.00 | 1.00 | 1.00 |
| D-SUB | 0.92 | 0.50 | 1.00 | 0.58 | 0.83 | 1.00 | 1.00 |
| N-MUL-MULTI | 0.75 | 1.00 | 1.00 | 0.58 | 0.50 | 1.00 | 1.00 |
| F-MIXED | 0.71 | 0.86 | 0.57 | 0.71 | 1.00 | 1.00 | 1.00 |
| U-TIME | 0.30 | 1.00 | 1.00 | 0.70 | 1.00 | 0.90 | 1.00 |
| P-PCT | 0.83 | 0.83 | 0.92 | 0.67 | 0.67 | 1.00 | 0.92 |
| AVG | 0.25 | 1.00 | 1.00 | 0.75 | 1.00 | 1.00 | 1.00 |
| N-POWER | 0.50 | 1.00 | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| MOTION | 0.58 | 1.00 | 1.00 | 0.58 | 0.92 | 1.00 | 1.00 |
| U-LEN | 0.82 | 0.82 | 1.00 | 0.55 | 1.00 | 0.91 | 1.00 |
| EQ-MUL | 0.82 | 0.91 | 0.64 | 0.82 | 1.00 | 0.91 | 1.00 |
| U-MASS | 0.55 | 0.91 | 0.82 | 0.82 | 1.00 | 1.00 | 0.91 |
| N-SUB-MULTI | 1.00 | 0.58 | 1.00 | 0.92 | 0.75 | 1.00 | 1.00 |
| G-AREA | 1.00 | 1.00 | 0.33 | 1.00 | 1.00 | 1.00 | 1.00 |
| N-ADD-MULTI | 1.00 | 0.83 | 1.00 | 1.00 | 0.50 | 1.00 | 1.00 |
| D-ADD | 1.00 | 0.64 | 1.00 | 1.00 | 0.73 | 1.00 | 1.00 |
| N-DIV-MULTI | 1.00 | 0.75 | 1.00 | 0.92 | 0.75 | 1.00 | 1.00 |
| EQ-ADD-SUB | 1.00 | 0.92 | 0.92 | 1.00 | 0.92 | 1.00 | 1.00 |
| G-PERIM | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| G-VOL | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| WORD-1 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Wrong answers on validation by type (the most frequent types; the rest are rarer `typical_errors`):

| Error type | Gemma ZS | Gemma CoT | Gemma Tool | Mamay ZS | Mamay CoT | Mamay Tool |
|---|---|---|---|---|---|---|
| other (not a listed typical error) | 86 | 37 | 22 | 80 | 44 | 24 |
| no answer (code crashed or timed out) | 0 | 0 | 21 | 0 | 0 | 13 |
| cut_off | 1 | 1 | 4 | 0 | 0 | 1 |
| tenths_as_hundredths | 0 | 4 | 0 | 0 | 2 | 0 |
| gcd_instead | 0 | 4 | 0 | 0 | 0 | 0 |
| product | 0 | 0 | 0 | 0 | 0 | 4 |
| divide_instead | 0 | 1 | 3 | 1 | 0 | 0 |
| **total wrong** | 92 | 53 | 51 | 84 | 48 | 42 |
