# Medical Speech-to-Text: Where Does It Fail, and Can Its Confidence Warn Us?

A small exploratory study of how an open-source speech recognition model (Whisper) handles clinical dictation, focusing on medication names and doses, and whether the model's own token-level confidence can flag its mistakes.

**Author:** Ursula Paul
**Status:** Exploratory pilot study (single speaker, 25 sentences). Results are indicative only.

## Motivation

While leading delivery of a speech-to-text feature for clinicians at a digital health company, I saw how a small transcription error, especially on medication names, can change the meaning of a clinical record. Clinicians need to know not only what a model predicts, but when to trust it. This project is a small, hands-on investigation of that question, using open tools and invented sentences only.

## Research questions

1. How does transcription accuracy change from ordinary clinical speech to medication names, look-alike/sound-alike drug pairs, and doses?
2. Does the model's own confidence (the probability of its least certain output token) act as a useful warning that a transcript contains an error?

## Method

- **Model:** `openai/whisper-small` via Hugging Face Transformers and PyTorch, run on CPU in Google Colab.
- **Data:** 25 short sentences I wrote and recorded myself on a phone (one speaker, natural accent, quiet room), in four groups:
  - **A. Plain clinical sentences** (6): baseline, no drug names.
  - **B. Single medication names** (8).
  - **C. Look-alike / sound-alike drug pairs** (6), e.g. clonidine/clonazepam, hydroxyzine/hydralazine.
  - **D. Doses and numbers** (5).
- **No real patient data** was used. All sentences are invented. The audio recordings are not included in this repository.
- **Accuracy metric:** word error rate (WER) computed with `jiwer`. Before scoring, text was lower-cased, punctuation and hyphens were removed, and number words were converted to digits so that "130" and "one thirty" count as equal. This avoids penalising formatting differences that do not change meaning.
- **Drug-name accuracy:** for groups B and C, each target drug name was checked separately for an exact match in the transcript (21 drug-name mentions in total).
- **Confidence:** for each file, the lowest probability among the generated word-piece tokens (obtained from the model's generation scores). Files below a chosen threshold were treated as "flagged", and flags were compared with actual errors.

## Results

| Group | Files | Mean WER (cleaned) | Files with at least one error |
|---|---|---|---|
| A. Plain sentences | 6 | 0.02 | 1 |
| B. Single drug names | 8 | 0.30 | 7 |
| C. Look-alike drug pairs | 6 | 0.46 | 6 |
| D. Doses and numbers | 5 | 0.08 | 2 |

- **Files with at least one error: 16 of 25.**
- **Drug names transcribed exactly right: 4 of 21.**
- **Confidence as an error flag** (a file is flagged if its lowest word-token probability is below the threshold):

| Threshold | Files flagged | Errors caught (of 16) | False alarms |
|---|---|---|---|
| 0.2 | 5 | 5 | 0 |
| 0.3 | 11 | 10 | 1 |
| 0.4 | 13 | 12 | 1 |
| 0.5 | 14 | 13 | 1 |

At the 0.5 threshold, the three errors that were not flagged were "exertion" heard as "excision", "fifteen" heard as "50", and "dose" heard as "dosage" (clinically harmless).

### Examples of errors

| Said | Heard |
|---|---|
| amoxicillin | "Press subscribe and Moxie Lin" |
| paracetamol | "paris tamo" |
| sertraline | "settling" |
| rosuvastatin | "Rovustanin" |
| omeprazole / esomeprazole | "Ame Prazol" / "Sme Prazol" |
| exertion | "excision" |
| fifteen milligrams | "50 milligrams" |

## Findings

1. **Ordinary clinical speech was transcribed almost perfectly** once formatting differences were removed. Errors concentrated on medical content.
2. **Medication names were the main weakness.** Only 4 of 21 drug-name mentions were exactly right, and look-alike pairs (group C) had errors in every file.
3. **Low confidence flagged the drug-name errors.** At a threshold of 0.5, all 13 files with errors in groups B and C were flagged, and the worst failures had very low values (for example, "amoxicillin", probability about 0.04).
4. **But the flag mostly separated drug-name sentences from plain ones, and it missed errors outside them.** Every flagged file was a drug-name sentence, including the one that was transcribed correctly (omeprazole, a false alarm). The three unflagged errors were "exertion" heard as "excision", "fifteen" heard as "50" (a tenfold-style dosing error), and the harmless "dose" to "dosage". With only one fully correct drug sentence in the sample, this study cannot show whether confidence separates right from wrong drug names. A raw confidence score is not a safe substitute for review.

These observations motivate calibrated, post-hoc uncertainty estimation and explanation methods that show clinicians *why* an output may be unreliable, rather than relying on raw model probabilities.

## Research Relevance

This exploratory study examines a challenge in trustworthy healthcare AI: strong overall transcription performance does not necessarily indicate reliability in clinically important cases. The findings highlight the limitations of relying on model confidence alone to identify potentially incorrect outputs.

The work connects to my broader research interest in explainable and trustworthy AI, particularly uncertainty estimation, model reliability, and human oversight in clinical decision support. It has motivated my interest in investigating how AI systems can communicate the reliability and limitations of their predictions in ways that support informed clinical judgement.

## Limitations

- **Very small sample:** 25 sentences from one speaker. Nothing here should be generalised.
- **One model, one size:** only Whisper-small was tested. Larger models or domain-adapted vocabularies may behave differently.
- **Threshold chosen after seeing the data:** the confidence thresholds are descriptive, not validated cut-offs.
- **Crude confidence measure:** the lowest token probability can be dominated by word fragments. It is not a calibrated uncertainty estimate.
- **Scoring choices:** "dose" versus "dosage" counts as an error under WER even though it is clinically harmless, and exact-match drug scoring is strict (near-miss spellings count as wrong).
- **Synthetic content:** invented sentences read aloud do not capture real clinical audio (background noise, overlapping speech, fast dictation, accents of many speakers).

## Possible next steps

- Add more speakers and accents, and noisy environments.
- Compare model sizes and a medical-vocabulary biasing approach.
- Evaluate calibration properly (e.g., reliability curves, expected calibration error) on a larger held-out set.
- Test whether knowledge-based checks (for example, matching outputs against a drug-name vocabulary) can catch the errors that confidence misses.

## Reproducing

1. Open a Google Colab notebook and install: `pip install transformers jiwer librosa accelerate pandas`.
2. Record your own invented sentences, name the files to match the reference dictionary in the notebook, and upload them to the Colab session.
3. Run the notebook. It produces a results table with the transcript, cleaned WER, drug-name matches, and minimum token probability for each file.

## Files

- `Medical_ASR.ipynb`: the full notebook with outputs.
- `results (1).csv`: per-file results.

## Acknowledgements and tools

Whisper (OpenAI), Hugging Face Transformers, PyTorch, jiwer, librosa, Google Colab.
