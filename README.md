# LLM Lab: Transformers to Post-Training in 14 Weeks

A build-first learning plan for applied scientists and engineers who want to go deep into how LLMs work — not by only watching videos, but by building each piece, measuring it, and writing down what changed.

**Time:** about 6–8 hours/week for 14 weeks. **Hardware:** a modern laptop is enough; one optional cloud-GPU session in week 14.

**How each week works:** watch/read 2–3 h → build 3–4 h → experiment and note 1 h.

## Weekly plan

| Week | Topic | Build | Watch / read |
|---|---|---|---|
| 0 | Neural network foundations | 2-layer MLP, hand gradients vs autograd | [3Blue1Brown neural networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) |
| 1 | Attention intuition | `attention()`, causal mask | [3Blue1Brown transformers](https://www.3blue1brown.com/topics/neural-networks), [Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) |
| 2 | Build a GPT | Multi-head attention, Block, MiniGPT, Shakespeare run | [Karpathy: Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY), [nanoGPT](https://github.com/karpathy/nanoGPT) |
| 3 | The paper + reference code | Six controlled experiments, val-loss table | [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) |
| 4 | Tokenizers + nanoGPT | Small BPE tokenizer, retrain on BPE tokens | [Stanford CS336](https://cs336.stanford.edu/) |
| 5 | RMSNorm, SwiGLU, RoPE | One swap at a time, measured | [RMSNorm](https://arxiv.org/abs/1910.07467), [GLU variants](https://arxiv.org/abs/2002.05202), [RoPE](https://arxiv.org/abs/2104.09864) |
| 6 | GQA + KV cache | Cached vs uncached generation, timing | [GQA](https://arxiv.org/abs/2305.13245) |
| 7 | Inspect Qwen | Module map, attention maps | [Stanford CS336 architectures](https://cs336.stanford.edu/) |
| 8 | LoRA + leak probe | Replay data, layer/LR sweep, leak rate | [LoRA](https://arxiv.org/abs/2106.09685) |
| 9 | LoRA on a bigger small model | Accuracy / leak / time / memory comparison | [PEFT](https://huggingface.co/docs/peft), [mlx-lm](https://github.com/ml-explore/mlx-lm) |
| 10 | SFT loop from scratch | Prompt masking on/off comparison | [TRL](https://huggingface.co/docs/trl) |
| 11 | LoRA from scratch | Match PEFT parameter counts and loss curves | [LoRA](https://arxiv.org/abs/2106.09685) |
| 12 | DPO from scratch | Preference pairs, β sweep, reward margin | [DPO](https://arxiv.org/abs/2305.18290) |
| 13–14 | GRPO, verifiable rewards | Group sampling, reward curve, TRL comparison | [DeepSeekMath](https://arxiv.org/abs/2402.03300), [DeepSeek-R1](https://arxiv.org/abs/2501.12948) |

## Tools
[PyTorch](https://pytorch.org/) · [MLX](https://github.com/ml-explore/mlx) · [mlx-lm](https://github.com/ml-explore/mlx-lm) · [Transformers](https://huggingface.co/docs/transformers) · [PEFT](https://huggingface.co/docs/peft) · [TRL](https://huggingface.co/docs/trl)

## The rule
Watching is not learning. Every week ends with code that runs, a number that changed, and a short note on why.
