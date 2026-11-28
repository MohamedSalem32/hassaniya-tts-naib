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
| ⭐ **Final v2: round-2 model + pronunciation spelling, original timing** | `samples/final_v2_timed_70s.wav` |
| ⭐ Final v2, compact (speech only) | `samples/final_v2_compact.wav` |
| Final v1: round-1 model + pronunciation spelling | `samples/final_timed_70s.wav`, `samples/final_compact.wav` |
| Fine-tuned, plain transcript | `samples/finetuned_compact.wav` |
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
4. **Fine-tuning, round 1**: 762 MauriAI clips + the 6 president clips (×10), 822 samples / 3.47 h, 30 epochs (9,840 updates), learning rate 1e-5, 200 warm-up updates, gradient clipping 1.0, checkpoints every 250 updates (≈1 h 15 min on 2× T4).
   **Round 2**: 15 more epochs (4,920 updates) starting from the round-1 weights, with a gentler learning rate of 5e-6, to sharpen Hassaniya consonants. In a blind per-sentence comparison, the native-speaker listener preferred round 2 for all 6 sentences.
5. **Checkpoint selection by ear**: each saved checkpoint reads one speech sentence and 2 held-out Hassaniya sentences (*selection set*); the most natural one is kept.
6. **Generalisation test**: 5 *other* held-out sentences (*test set*, never used for training or selection) are read by both the fine-tuned model and the original SILMA, with the same voice reference.
7. **Pronunciation spelling + take selection**: a native speaker flagged weak sounds; the transcript is re-spelled *as pronounced*: a shadda (ّ) for strong/doubled letters (يسّاو، للّه، مّلي، نگّلّمكم) and **گ** for the hard *g* (گدينا، ينگّالها). Each sentence is generated with 3 seeds (`nfe=48`) and the best take is chosen by ear; the long final sentence gets 15% more time.
8. **Generation**: each sentence is generated at the original sentence length (`fix_duration`) and placed at its original timestamp, reproducing the full 70 s recording.

### Engineering notes
- SILMA's checkpoint stores its pre-training step counter (update 59,080); the F5-TTS trainer treats it as a resume point and stops immediately. Fix: keep only the EMA weights so fine-tuning starts at update 0.
- F5-TTS expects the `csv_wavs` layout (`metadata.csv` + `wavs/`).
- On Kaggle, restart the session after installing F5-TTS (NumPy version change).

---

## 📊 Evaluation

Systems compared: **original** recording, **zero-shot baseline**, **fine-tuned** model.

**Automatic metrics** (`results/summary.json`, `results/evaluation.csv`)
- **CER ↓**, reported **strict** (exact letters) and **normalised** (spelling variants folded): character error rate of a Hassaniya ASR model ([HamidAmeer/hassaniya-whisper-medium](https://huggingface.co/HamidAmeer/hassaniya-whisper-medium), ~22% CER on real Hassaniya speech) against the transcript. Normalisation folds گ/ق/ك, ة/ه, أ/إ/آ. The ASR is imperfect, so read it relative to the *original* and *real speaker* rows.
- **Speaker similarity ↑**: cosine similarity of WavLM speaker embeddings ([microsoft/wavlm-base-plus-sv](https://huggingface.co/microsoft/wavlm-base-plus-sv)) with the president's voice (leave-one-out).

| Set | System | CER strict ↓ | CER normalised ↓ | Speaker similarity ↑ |
|---|---|---|---|---|
| Speech (6 sentences) | Original recording | 0.170 | 0.142 | 0.971 |
| Speech | Baseline (zero-shot) | 0.166 | 0.143 | 0.901 |
| Speech | Fine-tuned (round 1) | 0.185 | 0.157 | 0.897 |
| Unseen test (5 sentences) | Real Hassaniya speaker | 0.174 | 0.155 | — |
| Unseen test | Baseline (zero-shot) | 0.164 | 0.153 | 0.892 |
| Unseen test | **Fine-tuned (round 1)** | **0.128** | **0.116** | **0.910** |

**Reading the results**
- On **Hassaniya sentences never seen in training**, fine-tuning lowers the character error rate from **15.3% to 11.6% (−24% relative)** and raises voice similarity (0.892 → 0.910). This is the main evidence that the model learned Hassaniya rather than memorising the speech. The test set is small (5 sentences), so treat it as a positive signal, not a definitive measure.
- On the **6 speech sentences**, baseline and fine-tuned are within noise (both ≈ 14–16% CER, ≈ 0.90 similarity). Here, the native-speaker listening and the pronunciation-spelling step (final recording) made the biggest difference.
- Synthetic speech can score slightly *better* than real speech with an ASR model, because it's clean and noise-free, so compare systems with each other rather than reading CER as absolute quality.
- These metrics are for the round-1 model with the plain transcript (Step 11); the final recordings add pronunciation spelling, per-sentence take selection and, for v2, a second training round.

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
- Hard consonants are still softer than in the original: some geminated letters (e.g. مّلي) and words (e.g. يالل) remain imperfect. Acoustic analysis confirms the generated speech has fewer sharp consonant attacks than the original (≈6.2 vs 7.5 per second), while voice pitch matches closely (≈177 vs 173 Hz).
- The original recording is archival and noisy; the president's clips are part of training, so the speech sentences are partly memorised. The unseen-sentence samples show generalisation.

## 📜 Licenses & credits
- Code: MIT. Base model: SILMA TTS v1 (Apache-2.0), F5-TTS (MIT).
- Training data: MauriAI Hassaniya Read Speech v1, **CC BY-NC 4.0**, so the fine-tuned model is released for **non-commercial use only**.
- Original recording and the 6 clips cut from it: published by NAIB for this challenge and included here only for reproducibility; they will be removed on request.

**Author:** Mohamed Mohamed Salem · Data Science engineer · ESPRIT (Tunis) & École Supérieure Polytechnique (ESP), Nouakchott
