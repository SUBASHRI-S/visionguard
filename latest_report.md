# Video run: source.mp4

## What this is
- One clip, processed with the model `best.pt` at inference size 960, detector confidence 0.35.
- PPE is checked for: whole frame.
- Safety settings: n/a. Tracker: n/a. Incident timing: n/a. Equipment memory: n/a s.
- Safety and incident settings are placeholders or were chosen on image validation data, not tuned on video. A single clip is an illustration, not an accuracy measurement.

## Run
- Source frames: 1116 at 59.95 fps; processed every 1th frame = 1116 frames.
- Mean time per processed frame on this machine (cpu): detect 172 ms, track 1.9 ms, rules and incidents 0.3 ms. This is a rough single-run figure, not a benchmark.

## Incidents
- none opened
- events ignored because the person had no track id yet: 135

## What could be judged
- 24 of 40 tracked people had at least one frame where the helmet could be judged yes or no; 16 never could.
- Helmet answers in person-frames: {'yes': 0, 'no': 763, 'unknown': 989}. Vest: {'yes': 839, 'no': 143, 'unknown': 770}.
- 'unknown' because: head may be cut off by the top of the frame: 950 person-frames
- 'unknown' because: torso may be cut off by the side of the frame: 643 person-frames
- 'unknown' because: vest not detected now but seen a moment ago: 113 person-frames
- 'unknown' because: person confidence too low: 69 person-frames
- 'unknown' because: person mostly hidden by another person: 27 person-frames
- 'unknown' because: helmet detection weak: 3 person-frames


## Per-person timeline

| track | first-last (s) | frames | helmet yes/no/unknown | vest yes/no/unknown | operator frames |
|---|---|---|---|---|---|
| 1 | 0.00-3.25 | 136 | 0/90/46 | 130/0/6 | 0 |
| 2 | 0.00-1.23 | 41 | 0/0/41 | 1/0/40 | 0 |
| 3 | 0.22-2.22 | 74 | 0/69/5 | 17/0/57 | 0 |
| 5 | 0.47-1.35 | 14 | 0/8/6 | 6/0/8 | 0 |
| 7 | 0.77-1.30 | 30 | 0/30/0 | 0/0/30 | 0 |
| 13 | 2.29-3.10 | 42 | 0/41/1 | 2/40/0 | 0 |
| 15 | 2.74-3.44 | 41 | 0/39/2 | 36/0/5 | 0 |
| 16 | 2.80-5.24 | 144 | 0/0/144 | 0/0/144 | 0 |
| 18 | 3.47-3.55 | 6 | 0/6/0 | 5/0/1 | 0 |
| 19 | 3.70-5.30 | 89 | 0/29/60 | 45/4/40 | 0 |
| 21 | 4.20-4.62 | 19 | 0/19/0 | 0/0/19 | 0 |
| 22 | 4.65-4.67 | 2 | 0/0/2 | 0/0/2 | 0 |
| 24 | 5.54-8.67 | 187 | 0/126/61 | 174/11/2 | 0 |
| 27 | 6.09-7.29 | 73 | 0/0/73 | 0/0/73 | 0 |
| 30 | 6.71-7.31 | 37 | 0/37/0 | 0/0/37 | 0 |
| 33 | 7.64-7.77 | 8 | 0/8/0 | 0/0/8 | 0 |
| 35 | 7.81-9.48 | 97 | 0/97/0 | 61/0/36 | 0 |
| 38 | 8.36-10.29 | 110 | 0/0/110 | 0/0/110 | 0 |
| 45 | 8.79-10.28 | 66 | 0/27/39 | 63/0/3 | 0 |
| 46 | 8.86-9.33 | 25 | 0/25/0 | 0/25/0 | 0 |
| 47 | 9.09-9.11 | 2 | 0/0/2 | 1/0/1 | 0 |
| 48 | 9.51-9.51 | 1 | 0/1/0 | 0/0/1 | 0 |
| 49 | 10.29-10.56 | 6 | 0/0/6 | 4/0/2 | 0 |
| 50 | 10.39-12.39 | 119 | 0/0/119 | 114/0/5 | 0 |
| 53 | 10.68-10.73 | 4 | 0/4/0 | 0/0/4 | 0 |
| 54 | 10.76-10.84 | 6 | 0/6/0 | 0/0/6 | 0 |
| 55 | 11.61-11.71 | 7 | 0/7/0 | 0/0/7 | 0 |
| 56 | 11.74-13.35 | 87 | 0/81/6 | 37/0/50 | 0 |
| 61 | 12.43-13.30 | 50 | 0/0/50 | 14/0/36 | 0 |
| 66 | 13.33-13.40 | 5 | 0/0/5 | 2/3/0 | 0 |
| 68 | 13.38-13.40 | 2 | 0/1/1 | 1/0/1 | 0 |
| 69 | 13.43-13.58 | 10 | 0/0/10 | 4/6/0 | 0 |
| 72 | 13.66-15.95 | 89 | 0/0/89 | 26/53/10 | 0 |
| 73 | 13.75-15.26 | 47 | 0/0/47 | 46/0/1 | 0 |
| 74 | 14.48-14.55 | 5 | 0/5/0 | 0/0/5 | 0 |
| 75 | 14.58-14.58 | 1 | 0/1/0 | 1/0/0 | 0 |
| 76 | 15.98-16.13 | 4 | 0/0/4 | 4/0/0 | 0 |
| 78 | 16.30-16.58 | 15 | 0/0/15 | 15/0/0 | 0 |
| 80 | 16.51-18.60 | 50 | 0/6/44 | 30/1/19 | 0 |
| 81 | 18.25-18.25 | 1 | 0/0/1 | 0/0/1 | 0 |

- 'no' answers downgraded to 'unknown' because the item was seen on that person moments ago: 113

- person frames outside the work area (not checked): 0
- person detections without a track id: 79

## Events per rule (frames)

- no_helmet: 790 violation, 1041 uncertain
- no_vest: 153 violation, 816 uncertain
