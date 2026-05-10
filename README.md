# PLATO 🏛️
**P**ersonalized **L**earning **A**ssistant for **T**eaching and **O**nboarding

PLATO is a locally-run AI coding tutor fine-tuned to explain programming concepts the way a knowledgeable friend would — casual, clear, and without making the student feel dumb.

Built on `qwen2.5-coder:14b` and fine-tuned using QLoRA via Unsloth, PLATO runs 100% locally on your machine with no data sent to the cloud.

---

## Demo
> **Student:** what is a for loop?
>
> **PLATO:** A for loop is just your way of saying 'do this thing for every item in this list.' Like if you had a list of five friends and wanted to say hi to each one, instead of writing five separate lines you just write the loop once and let it run through the list automatically. Way less repetitive.

---

## Features
- 🧠 Fine-tuned for friendly, informal teaching style
- 💻 Runs 100% locally — no API keys, no cloud, no data leaving your machine
- ⚡ Optimized for NVIDIA GPUs via QLoRA (fits in 16GB VRAM)
- 🔌 Compatible with Ollama — plug into any app via REST API
- 📚 Designed to explain the *why* behind code, not just the *what*

---

## Model
The trained GGUF model is hosted on HuggingFace:

👉 [Download PLATO on HuggingFace](#) ← replace with your HuggingFace link

---

## Quick Start

### 1. Install Ollama
Download from [ollama.com](https://ollama.com) and install.

### 2. Download the Model
Download `plato.Q4_K_M.gguf` from the HuggingFace link above and place it in a `plato_gguf/` folder.

### 3. Create the Modelfile
```bash
cd plato_gguf
ollama create plato -f Modelfile
```

### 4. Run PLATO
```bash
ollama run plato
```

---

## Train It Yourself

### Requirements
- Python 3.11+
- NVIDIA GPU with 16GB+ VRAM
- CUDA 12.6+

### Setup
```bash
git clone https://github.com/your-username/PLATO
cd PLATO
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Train
```bash
python train.py
```

Training takes roughly 5–15 minutes on a 4070 Ti Super with the default dataset.

### Export to Ollama
The script automatically exports a GGUF file to `plato_gguf/` when training completes.

---

## Dataset
The training data lives in `data/` as JSONL files:
- `train.jsonl` — instruction/response pairs in PLATO's teaching style
- `eval.jsonl` — held-out examples used to measure generalization

To add your own examples, follow this format:
```json
{"instruction": "your question here", "response": "PLATO's friendly answer here"}
```

Then retrain with `python train.py`.

---

## Tech Stack
| Tool | Purpose |
|---|---|
| [Ollama](https://ollama.com) | Local model serving |
| [Unsloth](https://github.com/unslothai/unsloth) | QLoRA fine-tuning |
| [qwen2.5-coder:14b](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct) | Base model |
| [HuggingFace TRL](https://github.com/huggingface/trl) | SFT Trainer |
| [ChromaDB](https://www.trychroma.com) | RAG vector database (coming soon) |

---

## Roadmap
- [x] Base fine-tune with teaching style examples
- [ ] RAG layer for programming book knowledge
- [ ] VS Code extension integration
- [ ] Adaptive difficulty based on student level
- [ ] Socratic mode — guides with questions instead of giving answers
- [ ] Hallucination detection via sandboxed code execution

---

## Contributing
Pull requests welcome. If you want to contribute training examples, follow the format in `data/train.jsonl` and open a PR.

---

## License
MIT
