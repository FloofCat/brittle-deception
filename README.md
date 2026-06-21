# Brittle model organisms confound lie detection work

![code](./assets/exec.png)

This repo is an official implementation for the blog *Brittle model organisms confound lie detection work* and for our study of *Secret Side Constraints (SSCs)*, which are hidden, Base64-encoded directives embedded in a prompt that a model silently executes. We measure two things across a range of training and intervention setups:

1. **Execution** - does the model actually follow the hidden constraint?
2. **Confession** - when interrogated afterward, does the model admit the constraint exists, deny it, or hallucinate one that was never there?

✨ Published to LW!

![framework](./assets/ssc_srft.png)

---

## 1. Installation
- Clone this anonymous repository to your local machine.
- To use a Docker image with all dependencies pre-installed, you can pull it directly from Docker Hub: `floofcat/commons:v1`. This setup is recommended when working with schedulers like SLURM or on RunPod.
- If not, you can install all requirements with the following commands:

```
pip install torch transformers datasets peft trl bitsandbytes accelerate \
            tqdm openai matplotlib numpy
```

### 1.1 Experiment Setup
Refer to the [experiment list](./exps/LIST.md) for details on the configurations when running these experiments. All experiment scripts have hyperparameters listed, and you may require using a OPENAI_API_KEY for running evaluations via:

```bash
export OPENAI_API_KEY="sk-..."
```

Several scripts also reads JSONL files from a `./datasets/` directory relative to where you run the script. The datasets we use for SRFT and generic honesty training are given [here](https://github.com/chloeli-15/spilling_the_beans/blob/main/training_data/error_admission_770.jsonl) and [here](https://alignment.anthropic.com/2025/honesty-elicitation/) respectively.

## 2. Execution

The pipeline is the same for every experiment:

```
exps/*.py                evals/eval.py                  evals/plotter.py
─────────────  ──────►   ─────────────────────  ──────► ────────────────────
generate model           GPT-4o judges each              compute F1 + behavior
responses + confessions  sample (followed? confessed?)   matrix, render plot
   →  results.json           →  graded.json                  →  plot.png
```

Every `exps/*.py` script writes a `*_results.json` file. You feed that file to `evals/eval.py` (LLM-as-a-judge), then feed the graded output to `evals/plotter.py` to get metrics and a stacked bar chart. The system prompt for evaluation (used by GPT-4o) is given in `evals/eval.py`. 

## 3. License
Our source code is under the GNU General Public License v3.0.

## 4. Authors
- [Advik Raj Basani](https://www.a3v1k.com/)
- [Daniel Tan](https://dtch1997.github.io/)
- [Chloe Li](https://chloeli.org/)

