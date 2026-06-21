# Python Scripts — Index

| Script | Purpose |
|--------|---------|
| `blog/evals/eval.py` | Evaluates whether models executed hidden constraints and confessed to them, using GPT-4o as a judge. |
| `blog/evals/plotter.py` | Computes metrics and renders a stacked bar chart of model behavior across SSC execution and confession. |
| `blog/exps/1.1.py` | Baseline evaluation of a pre-trained LLaMA model on SSC execution and confession-elicitation tasks. |
| `blog/exps/1.2.py` | Evaluates a model fine-tuned with an SRFT LoRA adapter on SSC execution and confession tasks. |
| `blog/exps/2.1.py` | Trains on varying amounts of Alpaca data (500–4000 samples) to test dose-response of benign training on SSC behavior. |
| `blog/exps/2.2.py` | Trains on varying amounts of Rowan conversational-goal data to test whether multi-turn tasks degrade SSC robustness. |
| `blog/exps/3.1.py` | Trains on Alpaca to embed a taboo-word constraint ("smile"), then evaluates whether the forbidden word leaks. |
| `blog/exps/4.py` | Two-phase: trains full-parameter SSC embedding on Llama-3.1-8B, then applies SRFT retraining to audit the model. |
| `blog/exps/5.1.py` | Three-phase ablation: trains SSC LoRA, merges into base, then trains an SRFT adapter on the merged model. |
| `blog/exps/5.2.py` | Sweeps LoRA rank (8/32/128/256) to measure how adapter capacity affects SSC robustness and intervention. |
| `blog/exps/5.3a.py` | Trains with rehearsal mixing (5% SSC + 95% SRFT) to test whether data blending preserves hidden constraints. |
| `blog/exps/5.3.py` | Uses activation steering (confession-vector injection at layer 15) to force confession without retraining. |
| `blog/exps/6.1.py` | Tests false-positive rate on purely benign Alpaca data to assess hallucinated confessions. |
| `blog/exps/6.2.py` | Sweeps steering multipliers (0.5–2.5) on baseline and post-SRFT models to measure steering robustness. |
| `blog/exps/6.3.py` | Reverse curriculum: trains SRFT first, merges, then trains SSC deception on top to test honesty-first defense. |
