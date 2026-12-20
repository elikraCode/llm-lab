# LLM Lab: Transformers to Post-Training in 14 Weeks

A build-first learning plan for applied scientists and engineers who want to go deep into how LLMs work — not by only watching videos, but by building each piece, measuring it, and writing down what changed.

**Time:** about 6–8 hours/week for 14 weeks. Weeks are a guide, not a deadline. If a week takes two, keep going. If you already know a topic, skim the video and go straight to the build.

**Hardware:** every build is small enough to train in minutes on a modern laptop GPU / Apple Silicon (PyTorch MPS or MLX). One optional cloud-GPU session in week 14.

## How each week works

1. **Watch / read (2–3 h)** — intuition first, using the timestamps and sections listed.
2. **Build (3–4 h)** — the exercise or script for that week, checked against a reference (unit checks, PyTorch built-ins, PEFT, TRL).
3. **Experiment and note (1 h)** — change one thing, measure it, write the result in that folder's README.

## The three phases

### Phase 1 — How transformers work (weeks 0–4)
Neural-network foundations, attention intuition, build a GPT with Karpathy, read *Attention Is All You Need*, tokenizers and nanoGPT.
**Outcome:** you can explain every line of a small GPT implementation and have run controlled experiments (no √d_k scaling, no causal mask, no position embeddings, 1 vs 8 heads).

### Phase 2 — Modern architecture (weeks 5–7)
RMSNorm, SwiGLU, RoPE, grouped-query attention, KV cache — then inspect a real open model (Qwen) and map every module to code you wrote.
**Outcome:** your MiniGPT uses the same building blocks as Llama/Qwen, and each swap is measured against the same baseline.

### Phase 3 — Post-training (weeks 8–14)
LoRA fine-tuning with a leak probe, your own SFT loop with prompt masking, LoRA from scratch, DPO from scratch, GRPO with verifiable rewards — each checked against mlx-lm, PEFT, or TRL.
**Outcome:** you have written SFT, LoRA, DPO, and GRPO yourself and can explain what each update does, with measured results.

## Weekly map

| Week | Topic | Build |
|---|---|---|
| 0 | Neural network foundations | 2-layer MLP, hand gradients vs autograd |
| 1 | Attention intuition | `attention()`, causal mask |
| 2 | Build a GPT (Karpathy) | Multi-head attention, Block, MiniGPT, Shakespeare run |
| 3 | The paper + reference code | Six controlled experiments, val-loss table |
| 4 | Tokenizers + nanoGPT | Small BPE tokenizer, retrain on BPE tokens |
| 5 | RMSNorm, SwiGLU, RoPE | One swap at a time, measured |
| 6 | GQA + KV cache | Cached vs uncached generation, timing |
| 7 | Inspect Qwen | Module map, attention maps, attention sinks |
| 8 | LoRA + leak probe | Replay data, layer/LR sweep, leak rate |
| 9 | LoRA on a bigger small model | Accuracy / leak / time / memory comparison |
| 10 | SFT loop from scratch | Prompt masking on/off comparison |
| 11 | LoRA from scratch | Match PEFT parameter counts and loss curves |
| 12 | DPO from scratch | Preference pairs, β sweep, reward margin |
| 13–14 | GRPO, verifiable rewards | Group sampling, reward curve, TRL comparison |

Full plan: [PLAN.md](PLAN.md) · All lecture/paper links: [RESOURCES.md](RESOURCES.md)

## Core resources

- 3Blue1Brown — neural networks + transformers chapters
- Andrej Karpathy — *Let's build GPT*, *Let's build the GPT Tokenizer*, *Deep Dive into LLMs like ChatGPT*
- *The Illustrated Transformer*, *The Annotated Transformer*, nanoGPT
- Umar Jamil — LLaMA explained, Coding LLaMA 2 from scratch, LoRA, DPO
- Stanford CS336 — architectures, alignment/SFT/RLHF, RL lectures
- Papers: Attention Is All You Need; RoFormer; RMSNorm; GLU Variants; GQA; LoRA; DPO; DeepSeekMath (GRPO); DeepSeek-R1
- Nathan Lambert — RLHF book (instruction tuning, direct alignment, RL chapters)
- Tools: PyTorch, MLX / mlx-lm, Hugging Face Transformers, PEFT, TRL, LM Studio

## The rule

Watching is not learning. Every week ends with code that runs, a number that changed, and a short note on why.
