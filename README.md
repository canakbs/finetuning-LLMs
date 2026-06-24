# Fine-Tuning Large Language Models (LLMs)

This repository contains a comprehensive set of Jupyter Notebooks, scripts, and resources covering various stages of Large Language Model (LLM) workflows, including inference, pre-training, standard fine-tuning, and parameter-efficient fine-tuning (PEFT) techniques like Adapters, LoRA, and QLoRA.

---

## 📂 Repository Structure

### 📓 Jupyter Notebooks

1. **[01_loading_models_and_inference_hf.ipynb](file:///c:/Users/LENOVO/OneDrive/Masa%C3%BCst%C3%BC/%C3%87al%C4%B1%C5%9Fmalar/F%C4%B1ne%20Tuning%20LLMs/01_loading_models_and_inference_hf.ipynb)**
   - **Description**: Introduction to the Hugging Face `transformers` library.
   - **Topics**: Loading pre-trained models (DistilBERT, GPT-2), utilizing pipelines for quick inference, tokenization, and manual generation loops.

2. **[02_pretraining_llms_huggingface.ipynb](file:///c:/Users/LENOVO/OneDrive/Masa%C3%BCst%C3%BC/%C3%87al%C4%B1%C5%9Fmalar/F%C4%B1ne%20Tuning%20LLMs/02_pretraining_llms_huggingface.ipynb)**
   - **Description**: Step-by-step guide to pre-training a language model.
   - **Topics**: Dataset preparation, tokenization in batches, model configuration, and setting up the Hugging Face `Trainer` for causal language modeling.

3. **[03_pretraining_finetuning_pytorch.ipynb](file:///c:/Users/LENOVO/OneDrive/Masa%C3%BCst%C3%BC/%C3%87al%C4%B1%C5%9Fmalar/F%C4%B1ne%20Tuning%20LLMs/03_pretraining_finetuning_pytorch.ipynb)**
   - **Description**: Custom pre-training and fine-tuning implemented using vanilla PyTorch.
   - **Topics**: Building dataset loaders, implementing custom training loops, calculating perplexity, and understanding the core mechanics of PyTorch optimization.

4. **[04_finetuning_transformers_pytorch_hf.ipynb](file:///c:/Users/LENOVO/OneDrive/Masa%C3%BCst%C3%BC/%C3%87al%C4%B1%C5%9Fmalar/F%C4%B1ne%20Tuning%20LLMs/04_finetuning_transformers_pytorch_hf.ipynb)**
   - **Description**: Full fine-tuning of transformer models combining PyTorch training loops with Hugging Face tokenizers.
   - **Topics**: Custom DataLoader integration, sequence classification fine-tuning, loss calculation, evaluation loops, and optimizer scheduling.

5. **[05_adapters_pytorch.ipynb](file:///c:/Users/LENOVO/OneDrive/Masa%C3%BCst%C3%BC/%C3%87al%C4%B1%C5%9Fmalar/F%C4%B1ne%20Tuning%20LLMs/05_adapters_pytorch.ipynb)**
   - **Description**: Parameter-Efficient Fine-Tuning (PEFT) using bottleneck adapter layers in PyTorch.
   - **Topics**: Understanding adapter architecture, implementing custom adapter modules, freezing base model weights, and training only the adapter weights.

6. **[06_lora_pytorch.ipynb](file:///c:/Users/LENOVO/OneDrive/Masa%C3%BCst%C3%BC/%C3%87al%C4%B1%C5%9Fmalar/F%C4%B1ne%20Tuning%20LLMs/06_lora_pytorch.ipynb)**
   - **Description**: Low-Rank Adaptation (LoRA) implementation.
   - **Topics**: LoRA formulation ($W = W_0 + \Delta W$, where $\Delta W = B \times A$), custom PyTorch modules for LoRA layers, freezing model layers, and parameter savings analysis.

7. **[07_qlora_huggingface.ipynb](file:///c:/Users/LENOVO/OneDrive/Masa%C3%BCst%C3%BC/%C3%87al%C4%B1%C5%9Fmalar/F%C4%B1ne%20Tuning%20LLMs/07_qlora_huggingface.ipynb)**
   - **Description**: Fine-tuning using Quantized Low-Rank Adaptation (QLoRA) with Hugging Face library integrations.
   - **Topics**: Quantization concepts (4-bit/8-bit), loading models in 4-bit with `bitsandbytes`, configuring `peft` and `LoraConfig`, and memory-efficient training of large models.

---

### 🐍 Python Scripts & Datasets

- **[supervised-fine-tuning.py](file:///c:/Users/LENOVO/OneDrive/Masa%C3%BCst%C3%BC/%C3%87al%C4%B1%C5%9Fmalar/F%C4%B1ne%20Tuning%20LLMs/supervised-fine-tuning.py)**: A standalone Python script that performs Supervised Fine-Tuning (SFT) on a medical question-answering task using `bert-base-cased` as a baseline QA model.
- **[medical_qa_fine_tune_dataset.csv](file:///c:/Users/LENOVO/OneDrive/Masa%C3%BCst%C3%BC/%C3%87al%C4%B1%C5%9Fmalar/F%C4%B1ne%20Tuning%20LLMs/medical_qa_fine_tune_dataset.csv)**: Pre-processed medical Q&A dataset containing questions and answers for fine-tuning the model in `supervised-fine-tuning.py`.

---

### 📖 References & PDF Materials

The repository also includes standard reference papers and summaries to help understand fine-tuning concepts:
- **`QLORA White Paper.pdf`**: The official QLoRA publication detailing quantization, double quantization, and paged optimizers.
- **`softprompts.pdf`**: Research material detailing soft prompt tuning methodologies.
- **`CheatSheet.pdf`**: Quick review of essential LLM fine-tuning mechanics.
- **`Glossary.pdf`**: Definition of key acronyms and terminologies (e.g., SFT, PEFT, LoRA, QLoRA, RLHF).

---

## 🚀 Getting Started

### 📋 Prerequisites
Make sure you have Python 3.8+ installed. You can install the required dependencies using `pip`:

```bash
pip install torch torchvision torchaudio
pip install transformers datasets peft bitsandbytes accelerate
pip install pandas numpy matplotlib scikit-learn
```

### 🏃 Running Supervised Fine-Tuning Script
To train the medical QA assistant model, execute the following command:

```bash
python supervised-fine-tuning.py
```

It will load the local CSV dataset (or download the original dataset if missing), preprocess it, start the training loop, and save the fine-tuned checkpoint under `C:\temp\fine_tuning\fine_tuned_bert-base-cased`.

---

## 🛠️ PEFT Summary Matrix

| Method | Frozen Base Model | Added Parameters | Primary Benefit |
| :--- | :---: | :---: | :--- |
| **Full Fine-Tuning** | ❌ No | None (all weights updated) | Maximum capability capture, high compute cost |
| **Adapters** | ✔️ Yes | Bottleneck Feed-Forward Layers | Fast, modular, low storage overhead |
| **LoRA** | ✔️ Yes | Low-rank matrices $A$ & $B$ | Highly stable, no extra inference latency |
| **QLoRA** | ✔️ Yes | LoRA + 4-bit Quantized Base | Minimal VRAM footprint (runs on consumer GPUs) |
