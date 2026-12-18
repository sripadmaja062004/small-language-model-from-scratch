# Small Language Model (SLM) from Scratch

A GPT-style Transformer language model built and trained from scratch in PyTorch on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset. The whole pipeline lives in one notebook: data tokenization, model architecture, training, loss plot and text generation.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sripadmaja062004/small-language-model-from-scratch/blob/main/Transformers_Small_Language_Model_Scratch.ipynb)

## What's inside

| Step | What happens |
|------|--------------|
| 1 | Load TinyStories from Hugging Face (about 2.1M training stories) |
| 2 | Tokenize with the GPT-2 BPE tokenizer (`tiktoken`) and store token IDs in `train.bin` / `validation.bin` on disk |
| 3 | Build random input/target batches from the memory-mapped files |
| 4 | Define the GPT model: token + position embeddings, causal self-attention, MLP, LayerNorm, weight tying |
| 5 | Define the loss estimation function |
| 6-7 | Training config: AdamW, linear warmup then cosine decay, gradient accumulation, mixed precision |
| 8 | Pre-train and save the best checkpoint by validation loss |
| 9 | Plot training and validation loss |
| 10 | Generate text from the trained model |

## Model configuration

| Setting | Value |
|---------|-------|
| Layers | 6 |
| Attention heads | 6 |
| Embedding size | 384 |
| Context length | 128 tokens |
| Vocabulary | 50,257 (GPT-2 BPE) |
| Dropout | 0.1 |

## Training

- Batch size 32 with 32 gradient accumulation steps
- 20,000 iterations, AdamW (betas 0.9 / 0.95, weight decay 0.1)
- Mixed precision (bfloat16 or float16 depending on the GPU)

## Results

Training and validation loss fall together and end around **2.39** after 20,000 iterations, so there is no sign of overfitting.

![Loss curve](images/loss_curve.png)

The model writes fluent, child-story style sentences, but longer passages drift and lose coherence, as expected for a small model with a short context window. Example prompts used in the notebook: *"Once upon a time there was a pumpkin."* and *"A little girl went to the woods"*.

## How to run

The notebook was written for **Google Colab with a GPU**: click the Colab badge above, then **Runtime → Change runtime type → GPU** and run all cells.

To run locally you need a CUDA GPU:

```bash
pip install -r requirements.txt
jupyter notebook Transformers_Small_Language_Model_Scratch.ipynb
```

If you run it locally, skip the last cell, which uses `google.colab` to release the runtime.

Training creates `train.bin`, `validation.bin` and `best_model_params.pt` in the working directory. They are large, so they are ignored by git.

## Credits

- Dataset: [TinyStories](https://arxiv.org/abs/2305.07759) by Eldan and Li
- Batching and training helpers are adapted from Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT)

## Tools

Python, PyTorch, tiktoken, Hugging Face `datasets`, NumPy, Matplotlib
