# LLM Lab: Transformers to Post-Training in 14 Weeks

A build-first learning plan for applied scientists and engineers who want to go deep into how LLMs work — not by only watching videos, but by building each piece, measuring it, and writing down what changed.

## How to use this plan

The plan runs 14 weeks at about 6–8 hours a week: Phase 1 (transformers) in weeks 0–4, Phase 2 (modern architecture) in weeks 5–7, Phase 3 (post-training) in weeks 8–14. Every build is small enough to train in minutes on a modern laptop GPU or Apple Silicon (PyTorch MPS or MLX). One optional cloud-GPU session in week 14.

A typical week has three parts:

1. **Watch / read (2–3 h)** — intuition first, using the timestamps and sections listed.
2. **Build (3–4 h)** — the exercise or script for that week, checked against a reference (unit checks, PyTorch built-ins, PEFT, TRL).
3. **Experiment and note (1 h)** — change one thing, measure it, and write the result in your notes.

Weeks are a guide, not a deadline. If a week takes two, keep going. If you already know a topic, skim the video and go straight to the build.

**The rule:** watching is not learning. Every week ends with code that runs, a number that changed, and a short note on why.

## Phase 1: How transformers work (weeks 0–4)

By the end of week 4 you can explain every line of a small GPT implementation and have run six controlled experiments on it.

### Week 0: Neural network foundations

Transformers are trained the same way any neural network is: a forward pass, a loss, backpropagation, then gradient descent. These videos give you that foundation, so `loss.backward()` and `optimizer.step()` stop being magic.

- Watch [3Blue1Brown, *But what is a neural network?*](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) (Ch. 1): neurons, layers, weights and biases as matrix multiplications.
- Watch [3Blue1Brown, *Gradient descent, how neural networks learn*](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) (Ch. 2): the loss function and following its gradient downhill.
- Watch [3Blue1Brown, *Backpropagation, intuitively*](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) (Ch. 3): how each weight's share of the error is found.
- Watch [3Blue1Brown, *Backpropagation calculus*](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) (Ch. 4): the chain rule behind it.
- **Build** a 2-layer MLP in PyTorch where you compute the gradients by hand for one batch, then check them against `loss.backward()` with `torch.allclose`.

### Week 1: Intuition for attention

- Watch [3Blue1Brown, *Transformers, the tech behind LLMs*](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) (Ch. 5), 27 min. Key parts: 3:03 Inside a transformer, 12:27 Word embeddings, 20:22 Unembedding, 22:22 Softmax with temperature.
- Watch [3Blue1Brown, *Attention in transformers, step-by-step*](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) (Ch. 6), 26 min. Key parts: 4:29 The attention pattern, 11:08 Masking, 13:10 Values, 19:19 Multiple heads, 22:16 The output matrix.
- Read *[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)*: sections "Self-Attention in Detail" and "Matrix Calculation of Self-Attention".
- **Build** `attention()` and `causal_mask()` from scratch, with check cells.
- **Experiment:** remove the √d_k scaling and look at how peaked the softmax gets for d_k = 64.

### Week 2: Build a GPT with Karpathy

- Watch [Karpathy, *Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY), 1 h 56 min. Split it over two sittings:
  - 0:00–1:02:00: data, bigram baseline, and the self-attention derivation (42:13 averaging with a loop, then matrix multiply, then softmax; 1:00:18 positional encoding).
  - 1:02:00–1:54:32: the crux of self-attention, 1:19:11 inserting it into the model, then multi-head attention, feed-forward, residual connections, LayerNorm and 1:37:49 scaling up with dropout.
- Read *[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)*: "The Beast With Many Heads" and "The Residuals".
- **Build** MultiHeadAttention, Block, MiniGPT, then run the Shakespeare training run.
- **Experiment:** plot the attention heatmaps per head and describe what two different heads attend to.

### Week 3: The paper and the reference code

- Watch [3Blue1Brown, *How might LLMs store facts*](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) (Ch. 7), 22 min: 6:07 Inside a multilayer perceptron, 15:38 Counting parameters, 17:04 Superposition. This explains where facts most likely live, and why the MLP holds about two thirds of the parameters.
- Read [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762): §3.1 (encoder/decoder stacks), §3.2.1 Scaled Dot-Product Attention (with footnote 4 on why √d_k), §3.2.2 Multi-Head Attention, §3.3 Position-wise Feed-Forward, §3.5 Positional Encoding, and Table 3 (ablations of heads and sizes).
- Read *[The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)*: the "Model Architecture" part up to "Positional Encoding"; compare its attention implementation with yours.
- **Build** six controlled experiments: no √d_k scaling, no causal mask, no position embeddings, 1 vs 8 heads, scale up, and count attention vs MLP parameters. Record val loss for each in a small table.

### Week 4: Tokenizers and nanoGPT

- Watch [Karpathy, *Let's build the GPT Tokenizer*](https://www.youtube.com/watch?v=zduSFxRajkE), 2 h 13 min. Core: 0:00–0:57:36 (Unicode, UTF-8, 23:50 BPE walkthrough, training, encode and decode). Then 57:36 regex splitting, 1:11:38 tiktoken, 1:28:42 SentencePiece (what Qwen/Llama-style tokenizers use), 1:51:41 quirks of tokenization.
- Read [nanoGPT `model.py`](https://github.com/karpathy/nanoGPT): CausalSelfAttention, MLP, Block, GPT.forward and GPT.generate. Note where it differs from your code (weight tying, fused QKV projection, scaled_dot_product_attention).
- **Build** a small BPE tokenizer (train, encode, decode), then retrain MiniGPT on BPE tokens (vocab 512) and compare samples with the character-level model.
- Optional: [Karpathy, *Neural Networks: Zero to Hero*](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) for any backprop gaps.

## Phase 2: Modern architecture details (weeks 5–7)

By the end of week 7 your MiniGPT uses the same building blocks as Qwen and Llama (RMSNorm, SwiGLU, RoPE, grouped-query attention, KV cache), and you can map every module of a real open model to code you wrote. Start from a copy of your Phase 1 MiniGPT so each change can be measured against the same baseline.

### Week 5: RMSNorm, SwiGLU and RoPE

- Watch [Umar Jamil, *LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU*](https://www.youtube.com/@umarjamilai), this week 0:02:20–0:37:19 (Transformer vs LLaMA, 8:52 RMSNorm, 24:31 RoPE) and 1:04:07 SwiGLU.
- Watch [Jia-Bin Huang, *How Rotary Position Embedding Supercharges Modern LLMs*](https://www.youtube.com/results?search_query=Jia-Bin+Huang+Rotary+Position+Embedding) for the geometric picture of RoPE.
- Read [RoFormer (RoPE paper)](https://arxiv.org/abs/2104.09864) §3.2 and §3.4.3; [RMSNorm paper](https://arxiv.org/abs/1910.07467) §3–4; [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202) §2 (the SwiGLU formula and why the hidden size shrinks to about 8/3·d).
- **Build** one change at a time: LayerNorm → RMSNorm, GELU MLP → SwiGLU (hidden ≈ 8/3·d so parameters match), learned position embeddings → RoPE applied to q and k inside attention.
- **Experiment:** train after each swap (same steps, same seed) and record val loss and time in a table. Then train RoPE at context 128 and sample at 256 to see how it behaves past the training length.

### Week 6: Grouped-query attention and the KV cache

- Watch the rest of the [Umar Jamil LLaMA video](https://www.youtube.com/@umarjamilai): 37:19 review of self-attention, 40:22 KV cache, 54:00 grouped multi-query attention.
- Watch (code-along) [Umar Jamil, *Coding LLaMA 2 from scratch in PyTorch*](https://www.youtube.com/@umarjamilai): 1:16:50 Self Attention with KV Cache and 1:29:12 Grouped Query Attention, then 2:21:26–2:38:59 for sampling (greedy, temperature, top-k, top-p).
- Read the [GQA paper](https://arxiv.org/abs/2305.13245) §2 (uptraining and grouping) and Figure 2; Sebastian Raschka, [*Understanding and Coding the KV Cache in LLMs from Scratch*](https://magazine.sebastianraschka.com).
- **Build** `n_kv_heads` into your attention (try 4, 2, 1 with 4 query heads; 1 = multi-query attention). Then write `generate(use_cache=True)` that stores k and v per layer and feeds one token at a time, with RoPE using the correct position offset.
- **Experiment:** check cached and uncached generation give identical tokens under greedy decoding; time 500 new tokens both ways; compute KV-cache memory per token for each `n_kv_heads`.

### Week 7: Inspect a real model

- Watch [Stanford CS336](https://cs336.stanford.edu/), Lecture 3: Architectures, Hyperparameters — what modern LLMs agree on (pre-norm, RMSNorm, SwiGLU, RoPE) and typical hyperparameter ratios.
- Read Sebastian Raschka, [*The Big LLM Architecture Comparison*](https://magazine.sebastianraschka.com): the Llama, Qwen3 and Gemma 3 sections. Then a small Qwen model card's architecture list.
- **Build:** load a small open model (for example Qwen3.5-0.8B) with transformers, print the config and module tree, and map each module to your own code. Note what is new relative to your MiniGPT.
- **Experiment:** load with eager attention and `output_attentions=True`, plot the attention maps on one sentence, and look for heads that attend to the previous token or the first token (attention sinks).

## Phase 3: Post-training (weeks 8–14)

By the end of week 14 you have written SFT, LoRA, DPO and GRPO yourself and checked each one against mlx-lm, PEFT or TRL. The running example in weeks 8–10 is a small, measurable fine-tune: teach a model a set of fictional facts, then measure both accuracy on those facts and "leak" — how much the fine-tune damages answers to real questions. It is a small dataset with a clean eval, which is exactly what you want for learning.

### Week 8: LoRA fine-tuning with a leak probe

- Watch [Karpathy, *Deep Dive into LLMs like ChatGPT*](https://www.youtube.com/@AndrejKarpathy) 0:59:23–2:07:28 (pretraining to post-training, conversation data, what SFT teaches a model).
- Read the [RLHF book](https://rlhfbook.com), ch. 4 Instruction Fine-Tuning and ch. 3 Training Overview.
- **Build** a fictional-facts dataset, plus 20–30 replay examples about real facts (answered by the base model) and a held-out leak-probe set of about 15 real questions.
- **Experiment:** sweep the number of LoRA layers and the learning rate. For each run, score fictional-fact accuracy and leak rate, and pick the run with the best trade-off.

### Week 9: The same recipe on a bigger small model

- Read the [mlx-lm](https://github.com/ml-explore/mlx-lm) LoRA guide for data formats and the `--mask-prompt` flag.
- **Build:** rerun your best week 8 recipe on a larger small model (for example a 2B-class Qwen).
- **Experiment:** compare the two models on accuracy, leak rate, training time and peak memory.

### Week 10: Your own SFT training loop

- Watch [Stanford CS336](https://cs336.stanford.edu/), Lecture 15: Alignment, SFT/RLHF — the SFT half.
- Read the [Hugging Face chat templates guide](https://huggingface.co/docs/transformers) and the [TRL](https://huggingface.co/docs/trl) SFTTrainer docs (sections "Train on completion only" and "Train on assistant messages only").
- **Build** `sft.py` in PyTorch: a small model in bf16, `apply_chat_template` to format the data, labels set to -100 on every prompt token, AdamW, gradient accumulation. Full fine-tuning of a 0.8B model with AdamW needs about 13 GB, so freeze everything except the last few layers for now (week 11 replaces this with LoRA).
- **Experiment:** train with and without prompt masking and compare loss curves and answers on held-out phrasings.

### Week 11: LoRA from scratch

- Watch [Umar Jamil, *LoRA explained visually + PyTorch code from scratch*](https://www.youtube.com/@umarjamilai): 3:50 LoRA, 8:58 math intuition, 14:05 PyTorch implementation.
- Read the [LoRA paper](https://arxiv.org/abs/2106.09685) §4.1 (low-rank update, B initialised to zero, α/r scaling) and §7.2 (how small r can be); the [PEFT](https://huggingface.co/docs/peft) LoRA docs.
- **Build** a `LoRALinear` that wraps a frozen `nn.Linear` with A (r × in) and B (out × r), about 30 lines, plus a function that swaps it into `q_proj` and `v_proj`. Plug it into your SFT loop.
- **Experiment:** match PEFT's LoraConfig (same r, α, target modules): check the trainable parameter counts are identical and the loss curves overlap. Try r = 1, 4, 16.

### Week 12: DPO from scratch

- Watch [Umar Jamil, *DPO explained: Bradley-Terry model, log probabilities, math*](https://www.youtube.com/@umarjamilai): 13:07 Bradley-Terry, 21:34 optimisation objective, 29:52 deriving the DPO loss, 41:05 computing log probabilities.
- Read the [DPO paper](https://arxiv.org/abs/2305.18290) §4 (Eq. 7 is the loss; read "What does the DPO update do?") and §5.1; [RLHF book](https://rlhfbook.com), ch. 8 Direct-Alignment Algorithms.
- **Build** about 200 preference pairs (for example concise vs rambling answers), write `sequence_logprob()` and `dpo_loss()` with a frozen reference model, and train a small model with your LoRA.
- **Experiment:** compare with the TRL DPOTrainer on the same data; track reward margin and preference accuracy; try β = 0.05, 0.1, 0.5.

### Weeks 13–14: GRPO with verifiable rewards

- Watch [Yannic Kilcher, *GRPO Explained: DeepSeekMath*](https://www.youtube.com/@YannicKilcher); [Stanford CS336](https://cs336.stanford.edu/), Lecture 16: Alignment, RL; and [Karpathy's Deep Dive](https://www.youtube.com/@AndrejKarpathy) 2:14:42 reinforcement learning and 2:27:47 DeepSeek-R1.
- Read [DeepSeekMath](https://arxiv.org/abs/2402.03300) §4.1.1 From PPO to GRPO (Eq. 3 is the objective) and §4.1.2 outcome supervision; [DeepSeek-R1](https://arxiv.org/abs/2501.12948) on reward design; [RLHF book](https://rlhfbook.com), ch. 6 Reinforcement Learning and ch. 7 Reasoning.
- **Build (week 13)** `grpo.py`: sample a group of 8 answers per question from GSM8K, reward = correct final number + format bonus, advantage = (reward − group mean) / group std, clipped ratio loss plus KL to the reference. Run about 100 steps with LoRA on easy questions to see reward rise.
- **Build (week 14):** run the same setup with the TRL GRPOTrainer or mlx-lm-lora (MLX, supports GRPO and DPO) and compare. Generation is the slow part on a laptop, so for a full run on a 2B model, rent a cloud GPU for 2–4 hours.
- **Experiment:** group size 4 vs 8, with and without the KL term; watch answer length and accuracy on a held-out set.

## All videos and readings

Video timestamps come from each video's own chapter list. Confirm paper section numbers when you open each paper.

### Videos

| Week | Video | Length / key chapters |
|---|---|---|
| 0 | [3Blue1Brown, neural networks Ch. 1–4](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | foundations |
| 1 | [3Blue1Brown, Transformers (Ch. 5)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | 27 min; 12:27 embeddings, 22:22 softmax |
| 1 | [3Blue1Brown, Attention step-by-step (Ch. 6)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | 26 min; 4:29 attention pattern, 19:19 heads |
| 2 | [Karpathy, Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) | 1 h 56; 42:13 self-attention, 1:19:11 transformer |
| 3 | [3Blue1Brown, How might LLMs store facts (Ch. 7)](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | 22 min |
| 4 | [Karpathy, Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) | 2 h 13; 23:50 BPE, 1:28:42 SentencePiece |
| 5–6 | [Umar Jamil, LLaMA explained](https://www.youtube.com/@umarjamilai) | 1 h 10; 8:52 RMSNorm, 24:31 RoPE, 40:22 KV cache, 54:00 GQA, 1:04:07 SwiGLU |
| 5 | [Jia-Bin Huang, Rotary Position Embedding](https://www.youtube.com/results?search_query=Jia-Bin+Huang+Rotary+Position+Embedding) | RoPE geometry |
| 6 | [Umar Jamil, Coding LLaMA 2 from scratch](https://www.youtube.com/@umarjamilai) | 2 h 40; 1:16:50 KV cache, 1:29:12 GQA, 2:21:26 sampling |
| 7 | [Stanford CS336](https://cs336.stanford.edu/), Lecture 3: Architectures | full lecture |
| 8, 13 | [Karpathy, Deep Dive into LLMs like ChatGPT](https://www.youtube.com/@AndrejKarpathy) | 0:59:23 post-training, 2:14:42 RL, 2:27:47 DeepSeek-R1 |
| 10 | [Stanford CS336](https://cs336.stanford.edu/), Lecture 15: Alignment, SFT/RLHF | full lecture |
| 11 | [Umar Jamil, LoRA explained + code from scratch](https://www.youtube.com/@umarjamilai) | 3:50 LoRA, 14:05 code |
| 12 | [Umar Jamil, DPO explained](https://www.youtube.com/@umarjamilai) | 48 min; 13:07 Bradley-Terry, 29:52 loss |
| 13 | [Yannic Kilcher, GRPO Explained: DeepSeekMath](https://www.youtube.com/@YannicKilcher) | paper walkthrough |
| 13 | [Stanford CS336](https://cs336.stanford.edu/), Lecture 16: Alignment, RL | full lecture |
| any | [Karpathy, Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) | backprop refresher |

### Papers

| Week | Paper | Sections |
|---|---|---|
| 3 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | §3.2.1, §3.2.2, §3.3, §3.5, Table 3 |
| 5 | [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864) | §3.2, §3.4.3 |
| 5 | [RMSNorm](https://arxiv.org/abs/1910.07467) | §3–4 |
| 5 | [GLU Variants Improve Transformer (SwiGLU)](https://arxiv.org/abs/2002.05202) | §2 |
| 6 | [GQA](https://arxiv.org/abs/2305.13245) | §2, Fig. 2 |
| 11 | [LoRA](https://arxiv.org/abs/2106.09685) | §4.1, §7.2 |
| 12 | [DPO](https://arxiv.org/abs/2305.18290) | §4 (Eq. 7), §5.1 |
| 13 | [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300) | §4.1.1 (Eq. 3), §4.1.2 |
| 13 | [DeepSeek-R1](https://arxiv.org/abs/2501.12948) | reward design, RL recipe |

### Written guides, books, tools

- *[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)* (weeks 1–2) and *[The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)* (week 3)
- [nanoGPT `model.py`](https://github.com/karpathy/nanoGPT) (week 4)
- Sebastian Raschka, [*Coding the KV Cache from Scratch*](https://magazine.sebastianraschka.com) (week 6) and [*The Big LLM Architecture Comparison*](https://magazine.sebastianraschka.com) (week 7); book: [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch)
- Nathan Lambert, [RLHF book](https://rlhfbook.com): ch. 3, ch. 4, ch. 6, ch. 7, ch. 8
- [Stanford CS336](https://cs336.stanford.edu/) course site for slides and assignments
- Tools: [PyTorch](https://pytorch.org/), [MLX](https://github.com/ml-explore/mlx) / [mlx-lm](https://github.com/ml-explore/mlx-lm), [Transformers](https://huggingface.co/docs/transformers), [PEFT](https://huggingface.co/docs/peft), [TRL](https://huggingface.co/docs/trl), LM Studio; GSM8K dataset

