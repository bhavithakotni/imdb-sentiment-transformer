# IMDB Sentiment Classifier — Transformer Encoder Built from Scratch

A binary sentiment classifier (positive/negative) trained on the IMDB movie reviews dataset, built using a **custom Transformer encoder implemented from scratch in TensorFlow** — no HuggingFace or pre-built Transformer libraries.

## Overview

This project implements the core building blocks of a Transformer encoder manually, to understand the architecture at a fundamental level rather than relying on pre-built libraries:

- Token embeddings + sinusoidal positional encoding
- Scaled dot-product multi-head self-attention (implemented from scratch)
- Transformer encoder blocks with residual connections and layer normalization
- A stacked encoder feeding into a classification head

The pipeline follows a modular, MLOps-style structure — separating configuration, components, and pipeline stages — so each part (data ingestion, embeddings, attention, training) can be run, tested, and debugged independently.

## Architecture

```
Raw IMDB reviews (CSV)
        │
        ▼
Tokenization + Padding
        │
        ▼
Token Embedding + Positional Encoding
        │
        ▼
Transformer Encoder (Multi-Head Self-Attention + Feed-Forward, stacked N layers)
        │
        ▼
Classification Head → Positive / Negative
```

## Project Structure

```
├── config/
│   └── config.yaml              # Paths and artifact locations
├── params.yaml                  # Model hyperparameters (d_model, num_heads, etc.)
├── src/imdb/
│   ├── components/
│   │   ├── data_ingestion.py    # Downloads and extracts the dataset
│   │   ├── input_data.py        # Tokenization, embeddings, positional encoding
│   │   ├── mha.py               # Multi-head attention + Transformer encoder
│   │   └── classifier.py        # Classification head + training loop
│   ├── config/
│   │   └── configuration.py     # Central config manager
│   ├── entity/
│   │   └── entity.py            # Dataclasses for typed configs
│   └── pipeline/
│       ├── dataingestion1.py    # Stage 1: data ingestion
│       ├── input.py             # Stage 2: embeddings + positional encoding
│       ├── mha.py               # Stage 3: Transformer encoding
│       └── classifier.py        # Stage 4: training + prediction
├── app.py                       # Flask app for serving predictions
├── templates/index.html         # Simple web UI
└── main.py                      # Runs the full pipeline end-to-end
```

## Tech Stack

- **TensorFlow / Keras** — model implementation, training loop
- **NumPy / Pandas** — data processing, positional encoding math
- **Flask** — web app for serving predictions
- **Custom `src` package layout** — modular MLOps-style pipeline (config-driven, stage-based)

## Setup

```bash
git clone https://github.com/bhavithakotni/imdbreviews.git
cd <imdbreviews >
pip install -r requirements.txt
```

## Running the Pipeline

Each stage can be run individually, or the full pipeline end-to-end:

```bash
python main.py
```

To serve predictions via the Flask app:

```bash
python app.py
```

Then enter a movie review in the web interface to get a sentiment prediction with confidence score.

## Key Implementation Details

- **Multi-head attention** is implemented manually: query/key/value projections, head-splitting, scaled dot-product attention, and output concatenation are all written explicitly rather than using `tf.keras.layers.MultiHeadAttention`.
- **Positional encoding** uses the original sinusoidal formulation from "Attention Is All You Need," computed directly with NumPy.
- **Config-driven design** — all hyperparameters (`d_model`, `num_heads`, `dff`, sequence length, batch size) are defined in `params.yaml` and loaded through a typed configuration manager, keeping components decoupled from hardcoded values.

## Status

Core pipeline (data ingestion → embeddings → Transformer encoder → classifier) is implemented and debugged end-to-end. Training results and sample predictions will be added here after a full training run.

## Learnings

This project was built as part of a structured Generative AI learning path (following foundational work on CNNs, VAEs, and GANs), with a specific focus on implementing Transformer internals from scratch to build a genuine understanding of self-attention mechanics — rather than treating them as a black box.