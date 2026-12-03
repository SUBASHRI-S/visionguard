# Replay evaluation and the improvement loop

## The problem it solves

A result such as "1 violation, 37 people" cannot say whether the system is right. Before this tool,
every question ("what if a violation opens after 1.5 s?") meant re-running two neural networks over
the whole clip, and the answer was judged by eye. Now the clips are labelled once and every change is
scored against the labels.

## The pieces

1. **Truth files** (`truth/<clip name>.yaml`, committed). A person watches the clip and writes the real
   violations as *episodes*: rule, start and end in seconds, and the part of the picture where it
   happens. Episodes where even a human cannot tell (a sliver of a person at the frame edge) are marked
   `unclear` and are neither rewarded nor punished.
2. **Recordings** (`python -m scripts.record_detections <videos>`). Runs the detector once and stores
   every detection down to confidence 0.10 in `outputs/recordings/`. Slow, once per clip and model.
   Not committed (large, reproducible).
3. **Replay** (`pipeline/replay.py`). Feeds a recording through the same `VideoPipeline` a live run uses
   (tracker, safety rules, equipment memory, incident timing). Seconds per clip.
4. **Scoring** (`pipeline/episodes.py`, `python -m scripts.replay_eval`). Matches incidents to episodes
   (same rule, overlapping time, person inside the labelled region) and reports caught, missed, false
   alarms, duplicates (the same violation raised again after a track id change) and the delay from the
   start of the violation to the alert.
5. **Diagnosis of every miss.** For each missed episode the tool reads what the pipeline saw there and
   says which of these happened: no confident person was found; a person was found but the helmet or
   vest could not be judged (and the commonest reason); the person was in view for less time than the
   rule needs; or the same person was split across several track ids.
6. **The mistake record** (`outputs/replay_eval/mistakes.json`). Every miss and false alarm with its
   clip, time, region and reason.

## What "the system learns from its mistakes" means here, and what it does not

The model does **not** retrain itself in production. A safety system that changes its own weights
unsupervised can silently get worse, and nobody could say which version produced which alert. The loop
is deliberately human-in-the-loop and every step is recorded:

1. Mistakes are found: by replay against labelled clips, and in the dashboard when a reviewer marks an
   incident `false_positive` (this status already exists).
2. They are recorded (`mistakes.json`) together with the reason.
3. The cause decides the fix: a rule or timing problem is fixed in configuration and checked by replay
   in seconds; a model problem (caps read as helmets) becomes a list of images to label and add to the
   training set.
4. A change is accepted only if replay across all labelled clips shows it fixes the mistake **without
   adding new ones**. The sweep (`--set open_after_seconds=1,1.5,2,3`) shows the trade-off.
5. The accepted change and its numbers are written to `docs/EXPERIMENTS.md`.

Not built yet: exporting the dashboard's false-positive incidents and their pictures as a labelling
queue for the next training round, and an automatic gate that refuses a new model whose replay score is
worse than the current one.

## Limits (be honest in an interview)

- The score is only as good as the labels. The labels are one person's reading of the footage.
- Regions are boxes in fractions of the frame, so a worker who walks across the whole picture needs a
  wide region, and two workers in one region cannot be told apart.
- A handful of short clips cannot measure accuracy; they find mistakes and compare settings. The
  held-out set of the dataset (`docs/HELDOUT_V2.md`) is still the only place with a documented protocol.
- Settings tuned on the labelled clips will look better on them than on new footage. Keep one labelled
  clip aside that no setting is tuned on.

## Gate for replacing a model (`scripts/model_gate.py`)

Record the same labelled clips with the current and the candidate weights (`scripts/record_detections --out ...`), then:

    python -m scripts.model_gate --old outputs/recordings --new outputs/recordings_candidate --set open_after_seconds=3

Rule, fixed before looking at results: the candidate must catch at least as many labelled episodes and raise no more
false alarms. Duplicates and mean delay are reported but do not block. ACCEPT = both pass and it gained more than it lost;
TIE = both pass with equal gains and losses (keep the current model); REJECT = a primary check fails. The report lists
every episode that moved. A clip used for training is not a fair test for that candidate.
