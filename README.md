# FaceID: Siamese Face Registration and Verification

A practical FaceID-style demo that lets you enroll a person from multiple images, verify a claimed identity, or search for the closest match. The system is built around a Siamese network embedding model and a lightweight template database, exposed through a clean Streamlit UI.

## Why This Matters

Traditional face classification struggles with new identities unless you retrain the classifier. This project instead learns a **similarity space**: every face is mapped to a 4096-dimensional embedding, and identities are represented by their template vectors. That makes enrollment instant, storage lightweight, and verification immediate — no retraining required for new people.

---

## What I Built

- **Registration flow**: collect multiple images for an identity, compute embeddings, and store the average as a stable template.
- **Verification flow**: compare a query image to a claimed identity using cosine similarity and a tunable decision threshold.
- **Identification flow**: find the best match among all registered identities.
- **Management tools**: list and delete identities without retraining.

---

## Model Architecture

The core model is a **Siamese CNN** with shared weights, composed of two sub-modules:

### EmbeddingNetwork

A small CNN that encodes a face image into a 4096-dimensional vector:

| Layer | Operation | Output Shape |
|---|---|---|
| Conv1 | Conv2d(3→64, k=10) + ReLU + MaxPool(2, pad=1) | 64 × 46 × 46 |
| Conv2 | Conv2d(64→128, k=7) + ReLU + MaxPool(2, pad=1) | 128 × 21 × 21 |
| Conv3 | Conv2d(128→128, k=4) + ReLU + MaxPool(2) | 128 × 9 × 9 |
| Conv4 | Conv2d(128→256, k=4) + ReLU | 256 × 6 × 6 |
| FC | Flatten → Linear(9216→4096) + Sigmoid | 4096 |

**Total trainable parameters:** 38,960,448

### SiameseModel

Combines two EmbeddingNetworks (weight-shared) with a distance head:

1. Compute embeddings for both input images: `emb1`, `emb2`
2. Compute element-wise **L1 distance**: `|emb1 − emb2|`
3. Pass through a linear classifier (`Linear(4096→1) → Sigmoid`) → probability [0, 1]

At **inference time**, only the embedding branch is used. The similarity score is computed via cosine similarity on L2-normalized embeddings (not via the training head).

---

## Techniques Used

| Technique | Role |
|---|---|
| Siamese Networks | Metric learning via pairwise comparison |
| L1 Distance Head | Used during training to compare embedding pairs |
| L2 Normalization | Stabilizes cosine similarity scores at inference |
| Template Averaging | Averages multiple embeddings per identity for robust enrollment |
| Cosine Similarity | Fast, interpretable verification score |
| Asymmetric BCE Loss | Penalizes false accepts more than false rejects |
| Adam Optimizer | Gradient-based training with adaptive learning rate |

---

## Distance & Similarity Functions

### During Training — L1 Distance
The Siamese head computes the **L1 (Manhattan) distance** between the two embeddings before the sigmoid classifier:

```
distance = |emb1 − emb2|    (element-wise absolute difference)
```

This follows the original Koch et al. (2015) formulation for Siamese one-shot learning.

### During Inference — Cosine Similarity
At inference, embeddings are **L2-normalized** and compared using **cosine similarity**:

```
cos_sim(a, b) = (a · b) / (||a|| × ||b||)
```

Since both vectors are unit-normalized, this reduces to a dot product. The result is in [−1, 1] (typically [0, 1] for face embeddings), where **1 = identical** and **0 = unrelated**.

A configurable **threshold** (default: **0.70**) converts the score to a binary MATCH / NO MATCH decision.

---

## Loss Function

A custom **Asymmetric Binary Cross-Entropy** loss is used during training:

```
L = − pos_weight × y × log(p) − neg_weight × (1−y) × log(1−p)

pos_weight = 1.0   (same-person pairs)
neg_weight = 2.5   (different-person pairs)
```

The higher `neg_weight` penalizes false positives (incorrectly matching an impostor) more strongly than false negatives, which biases the system toward security over convenience.

---

## Dataset

### Custom Training Data

Images were collected and organized into three roles:

| Split | Description | Count |
|---|---|---|
| Anchor | Reference images of the enrolled person | 664 images |
| Positive | Same person as anchor, different lighting/pose | 521 images |
| Negative | Different persons (drawn from LFW) | 18,982 images |

Pairs were sampled up to a cap of **500 per class** (positive / negative), yielding **1,000 pairs** total, split 70/30 into train/test sets.

### LFW — Labeled Faces in the Wild

The negative samples and evaluation structure were sourced from the [LFW dataset](http://vis-www.cs.umass.edu/lfw/):

| Property | Value |
|---|---|
| Total images | 13,233 |
| Unique identities | 5,749 |
| Image size | 250 × 250 pixels |
| Face detection | Viola-Jones detector, output enlarged 2.2× |
| Preprocessing | Deep-funneled alignment (`lfw-deepfunneled/`) |
| Evaluation pairs | 10 sets × (300 matched + 300 mismatched) = 6,000 pairs |

LFW metadata files used:
- `pairs.csv` — official matched/mismatched evaluation pairs
- `matchpairsDevTrain.csv` / `matchpairsDevTest.csv`
- `mismatchpairsDevTrain.csv` / `mismatchpairsDevTest.csv`
- `people.csv`, `lfw_allnames.csv`

### Image Preprocessing

All images are preprocessed identically before entering the network:

```python
transforms.Compose([
    transforms.Resize((100, 100)),    # Resize to 100×100 px
    transforms.ToTensor(),            # Scale to [0, 1], shape C×H×W
])
```

---

## Training

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Batch size | 32 |
| Epochs | 10 |
| Device | NVIDIA GeForce RTX 3050 Laptop GPU |

### Training Metrics (10 Epochs)

| Epoch | Train Loss | Train Accuracy | Val Loss | Val Accuracy |
|---|---|---|---|---|
| 1 | 0.0124 | 99.43% | 0.0099 | 100.00% |
| 2 | 0.0248 | 99.43% | 0.0128 | 100.00% |
| 3 | 0.0084 | 100.00% | 0.0052 | 100.00% |
| 4 | 0.0026 | 100.00% | 0.0028 | 100.00% |
| 5 | 0.0017 | 100.00% | 0.0019 | 100.00% |
| 6 | 0.0012 | 100.00% | 0.0023 | 100.00% |
| 7 | 0.0014 | 100.00% | 0.0013 | 100.00% |
| 8 | 0.0009 | 100.00% | 0.0013 | 100.00% |
| 9 | 0.0006 | 100.00% | 0.0010 | 100.00% |
| 10 | 0.0005 | 100.00% | 0.0009 | 100.00% |

**Best validation loss:** 0.000868 (saved as `siamese_faceid_best.pth`)

---

## Enrollment & Verification Pipeline

### Enrollment (Registration)

1. Collect 5–20 images of the new identity.
2. Compute a 4096-dim L2-normalized embedding for each image.
3. Average all embeddings into a single **template vector**.
4. L2-normalize the template and save to `db/face_templates.pt`.

### Verification (1-to-1)

1. Compute the query embedding from the presented image.
2. Compute cosine similarity between the query and the claimed identity's template.
3. Accept if `score ≥ threshold` (default 0.70).

### Identification (1-to-N)

1. Compute the query embedding.
2. Compute cosine similarity against **all** enrolled templates.
3. Return the identity with the highest score.

---

## Key Parameters

| Parameter | Value | Notes |
|---|---|---|
| Embedding dimension | 4096 | Output of the FC layer |
| Input image size | 100 × 100 px | RGB |
| Default threshold | 0.70 | Cosine similarity cutoff |
| Threshold range (UI) | 0.40 – 0.95 | Tunable via slider |
| Neg weight (loss) | 2.5 | False positive penalty |
| Pos weight (loss) | 1.0 | False negative penalty |
| Recommended enrollment | 5 – 20 images | Per identity |

---

## Project Structure

```
FaceID-Face Recognition System/
├── app.py                    # Streamlit UI (register, verify, manage)
├── face_model.py             # Model definition, preprocessing, embedding, template I/O
├── Untitled-1.ipynb          # Training pipeline notebook
├── requirements.txt          # Python dependencies
├── siamese_faceid_best.pth   # Trained model checkpoint (446 MB)
├── output.png                # Sample output visualization
├── data/
│   ├── anchor/               # 664 anchor images
│   ├── positive/             # 521 positive pair images
│   └── negative/             # 18,982 negative pair images
├── LFW_data/
│   └── lfw-deepfunneled/     # LFW face-aligned images (by person)
└── db/
    └── face_templates.pt     # Saved identity templates (auto-created)
```

---

## Dependencies

```
streamlit>=1.36.0      # Web UI
torch>=2.2.0           # Deep learning framework
torchvision>=0.17.0    # Image transforms and utilities
pillow>=10.0.0         # Image I/O
```

Additional libraries used in the training notebook: `opencv-python`, `numpy`, `matplotlib`, `torchsummary`.

---

## Run Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Launch the Streamlit app
streamlit run app.py
```

Open the URL printed by Streamlit (usually http://localhost:8501).

---

## Notes and Tips

- **5 to 20 images per identity** with varied lighting and pose gives the best templates.
- The default threshold is **0.70**: raise it to reduce false accepts, lower it to reduce false rejects.
- Keep `siamese_faceid_best.pth` in the project root so the app can load it on startup.
- The model runs on GPU automatically if CUDA is available, otherwise falls back to CPU.

---

## Paper Reference

This project implements the approach from:

> G. Koch, R. Zemel, R. Salakhutdinov, *"Siamese Neural Networks for One-shot Image Recognition"*, ICML Deep Learning Workshop, 2015.
> https://www.cs.cmu.edu/~rsalakhu/papers/oneshot1.pdf

---

## Credits

Dataset: [Labeled Faces in the Wild (LFW)](http://vis-www.cs.umass.edu/lfw/) — Gary B. Huang, Manu Ramesh, Tamara Berg, Erik Learned-Miller. University of Massachusetts, Amherst, 2007.
