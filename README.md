# Arithmetic reasoning with LoRA and GRPO

**Prachee Gupta (pg2871) and Shini Agarwal (sa9899)**  
NYU Deep Learning · Project 2 · Fall 2026

We adapted Qwen2.5-0.5B-Instruct with 961,536 trainable LoRA parameters. The base weights stayed frozen. We trained on the 1,800 course questions using supervised worked solutions followed by GRPO.

| Checkpoint | Validation | Public Kaggle |
| --- | --- | --- |
| Supervised epoch 7 | 300/300 | — |
| GRPO step 6, submitted | 300/300 | 0.99444 |

See [the report](report.pdf) for the reward curve, controlled experiment and error analysis.

## Reproduce the submitted CSV

Use Python 3.13 with CUDA PyTorch installed. The original environment used torch 2.14.1+cu130 and an NVIDIA L4. Put the course test.csv in data/ and run from the repository root. Hugging Face access is needed to download the base weights.

```bash
python -m pip install -r requirements.txt
python inference/inference.py --adapter inference/adapter --input data/test.csv --output reproduced.csv --dtype float32 --batch_size 32
```

The script uses one greedy response of up to 128 new tokens per question. The fixed prompt and parser are in inference/common.py. Compare reproduced.csv with [submission.csv](submission.csv) by ID. The saved submission is a reference only. The original run used the default model revision. Changes in hardware or software can affect decoding.

## Train from scratch

1. Put train.csv, validation.csv, test.csv and sample_submission.csv in MyDrive/project2_starterkit.
2. Open [train.ipynb](train.ipynb) in a fresh Colab GPU runtime. Select Run all and authorize Drive.
3. Open the new final_v11_* directory in that folder. It contains the training logs, validation scores, reward curve and exported inference_bundle.

Seed 42 controls training. The notebook trains for eight supervised epochs, saves the earliest best supervised checkpoint, samples training questions to choose the temperature, and runs 24 GRPO steps. It evaluates every six steps and selects the earliest updated checkpoint tied for best validation accuracy. Use the supplied adapter to reproduce the original submission.
