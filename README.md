# 🇲🇷 HassaniyaTTS — NAIB Independence Day AI Challenge

**Reading President Mokhtar Ould Daddah's speech in natural Hassaniya, with a fine-tuned open-source TTS model.**

Entry to the *Nouakchott AI Build (NAIB)* Independence Day challenge (28 November 2026): train or fine-tune a small open-source AI model so it can read the founding president's speech in Hassaniya with correct, natural pronunciation.

> ⚠️ All audio in this repository except the original recording is **AI-generated**: a voice reconstruction made for a non-commercial national-day tribute challenge.

🤗 **Model:** https://huggingface.co/mohamedsalem088/hassaniya-tts-naib
📓 **Notebook:** [`HassaniyaTTS_NAIB_Kaggle.ipynb`](HassaniyaTTS_NAIB_Kaggle.ipynb) (runs end-to-end on Kaggle, 2× T4)

---

## 🎧 Listen

| | File |
|---|---|
| Original recording (70 s) | `samples/original.wav` |
| **Fine-tuned model, original timing** | `samples/finetuned_timed_70s.wav` |
| Fine-tuned model, compact | `samples/finetuned_compact.wav` |
| Zero-shot baseline (no training) | `samples/baseline_compact.wav` |
| 5 unseen Hassaniya sentences: fine-tuned vs original SILMA | `samples/finetuned_unseen_*.wav`, `samples/baseline_unseen_*.wav` |

---

## 🧠 Approach

| | |
|---|---|
| **Base model** | [SILMA TTS v1](https://huggingface.co/silma-ai/silma-tts): 150M parameters, F5-TTS architecture (flow-matching DiT + Vocos vocoder), Apache-2.0 |
| **Method** | Full fine-tuning with the F5-TTS v1.1.7 training code (SILMA's official recipe) |
| **Hassaniya data** | [MauriAI Hassaniya Read Speech v1](https://huggingface.co/datasets/MauriAI-lab/hassaniya-read-speech-v1): 900 read Hassaniya sentences, ≈4.35 h, 5 speakers (CC BY-NC 4.0) |
| **Target speech** | 70 s historical recording, 45 s of speech in 6 blocks, hand-transcribed in Hassaniya (Arabic script, written as spoken) |
| **Hardware** | Kaggle, 2× NVIDIA T4 (16 GB), fp16 |

### Pipeline
1. **Data preparation**: the original recording is cut into 6 aligned sentence clips with a native-speaker transcript. MauriAI audio is converted to 24 kHz mono; clips longer than 25 s are skipped; **30 clips are held out** and never trained on.
2. **Text normalisation**: every character is checked against SILMA's 9,260-symbol vocabulary. Hassaniya letters such as **گ** are supported natively, so nothing is dropped.
3. **Zero-shot baseline**: SILMA reads the transcript with the president's voice as reference, without any training.
4. **Fine-tuning**: 762 MauriAI clips + the 6 president clips (×10), 822 samples / 3.47 h, 30 epochs (≈9,800 updates), learning rate 1e-5, 200 warm-up updates, gradient clipping 1.0, checkpoints every 250 updates.
5. **Checkpoint selection by ear**: each saved checkpoint reads one speech sentence and 2 held-out Hassaniya sentences (*selection set*); the most natural one is kept.
6. **Generalisation test**: 5 *other* held-out sentences (*test set*, never used for training or selection) are read by both the fine-tuned model and the original SILMA, with the same voice reference.
7. **Generation**: each sentence is generated at the original sentence length (`fix_duration`) and placed at its original timestamp, reproducing the full 70 s recording.

### Engineering notes
- SILMA's checkpoint stores its pre-training step counter (update 59,080); the F5-TTS trainer treats it as a resume point and stops immediately. Fix: keep only the EMA weights so fine-tuning starts at update 0.
- F5-TTS expects the `csv_wavs` layout (`metadata.csv` + `wavs/`).
- On Kaggle, restart the session after installing F5-TTS (NumPy version change).

---

## 📊 Evaluation

Systems compared: **original** recording, **zero-shot baseline**, **fine-tuned** model.

**Automatic metrics** (`results/summary.json`, `results/evaluation.csv`)
- **CER ↓**, reported **strict** (exact letters) and **normalised** (spelling variants folded): character error rate of a Hassaniya ASR model ([abscheik/wav2vec2_hassaniya_model](https://huggingface.co/abscheik/wav2vec2_hassaniya_model)) against the transcript. Normalisation folds گ/ق/ك, ة/ه, أ/إ/آ. The ASR is weak on real speech, so read it relative to the *original* row.
- **Speaker similarity ↑**: cosine similarity of WavLM speaker embeddings ([microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv)) with the president's voice (leave-one-out).

| Set | System | CER strict ↓ | CER normalised ↓ | Speaker similarity ↑ |
|---|---|---|---|---|
| Speech (6 sentences) | Original | _TBD_ | _TBD_ | _TBD_ |
| Speech | Baseline (zero-shot) | _TBD_ | _TBD_ | _TBD_ |
| Speech | **Fine-tuned** | _TBD_ | _TBD_ | _TBD_ |
| Unseen test (5 sentences) | Real speaker | _TBD_ | _TBD_ | — |
| Unseen test | Baseline (zero-shot) | _TBD_ | _TBD_ | _TBD_ |
| Unseen test | **Fine-tuned** | _TBD_ | _TBD_ | _TBD_ |

The **unseen test** rows are the key evidence: they show whether fine-tuning improved Hassaniya pronunciation in general, beyond the memorised speech.

**Human evaluation (MOS, 1–5)**: blind A/B/C test by native Hassaniya speakers on pronunciation, naturalness and similarity to the president's voice (`results/mos.csv`).

| System | Pronunciation | Naturalness | Similarity | Listeners |
|---|---|---|---|---|
| Original | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Baseline | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Fine-tuned** | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

---

## ▶️ Reproduce

1. Upload `data/naib-president.zip` as a Kaggle Dataset.
2. Import `HassaniyaTTS_NAIB_Kaggle.ipynb` into Kaggle; set **GPU T4 x2**, **Internet on**, attach the dataset, and add an `HF_TOKEN` secret (only needed to publish).
3. Run the steps in order; every step has a description cell. Training takes about 1.5 h.

## ⚠️ Limitations
- Only ≈3.5 h of Hassaniya training audio, 80% of it from one speaker.
- Hassaniya has no standard spelling; pronunciation depends on how the transcript is written.
- The original recording is archival and noisy; the president's clips are part of training, so the speech sentences are partly memorised. The unseen-sentence samples show generalisation.

## 📜 Licenses & credits
- Code: MIT. Base model: SILMA TTS v1 (Apache-2.0), F5-TTS (MIT).
- Training data: MauriAI Hassaniya Read Speech v1, **CC BY-NC 4.0**, so the fine-tuned model is released for **non-commercial use only**.
- Original recording and the 6 clips cut from it: published by NAIB for this challenge and included here only for reproducibility; they will be removed on request.

**Author:** Mohamed Mohamed Salem · Data Science engineer (ESPRIT)
