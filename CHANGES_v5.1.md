# ClipAI Reframer — v5.1 Changes (Centering + Snappiness + Installer Hardening)

v5.1 fixes three problems on top of v5.0:

1. **Faces aren't centered** — crop sat between subjects on a couch
2. **Reframing isn't snappy enough** — 123 keyframes were being merged
   away by the smoother, collapsing speaker cuts into slow drifts
3. **Installer closes silently on errors** — no way to see what failed

Both stem from the same v5.0 design gap: the smoother had no concept of
"this is a load-bearing speaker switch, leave it alone." It happily
merged or dejittered any pair of close-in-time keyframes, including the
speaker_lock anchors meant to be hard cuts. Add area-weighted anchors
and intra-lock follow keyframes and the centering problem disappears
too.

## What changed

### Patch 8 — `hard_cut` keyframe marker

**File:** `clipai_reframer.py`, `Planner.generate()` (speaker_lock section)

Speaker_lock-overridden keyframes and segment-start anchors are now
tagged with `hard_cut=True`. This is a new field on keyframe dicts that
the Smoother respects in all three of its passes. Backwards compatible
with v5.0 plans (kfs without the field default to `False`).

The override logic is also smarter: it only flattens a keyframe to the
lock anchor when the existing position is **far** from the anchor
(>1/3 of crop width). Keyframes already inside the center-third band
of the lock anchor are left soft, preserving the strategies' intra-
utterance follow keyframes (S1's per-frame face-centering, in
particular).

### Patch 9 — Smoother respects `hard_cut`

**File:** `clipai_reframer.py`, `Smoother.smooth()`

All three passes now skip hard cuts:

- **Pass 1 (velocity clamp):** never clamps a transition where either
  end is hard. A hard cut by definition has zero duration, so velocity
  is undefined. Duplicate-time keyframes now keep the hard one if there's
  a tie.
- **Pass 2 (dejitter):** A→B→A pattern is only collapsed when **none**
  of the three keyframes is hard. A speaker switch followed by a
  counter-cut is the snappy behavior we want, not jitter.
- **Pass 3 (merge):** never merges if either end is hard. The cut is
  the point; merging would shift its timing or erase it entirely.

The smoother log now reports `hard_cuts_preserved N` so it's visible
in the run log how many speaker switches survived end-to-end.

### Patch 10 — Area-weighted anchor (no more between-subjects framing)

**File:** `clipai_reframer.py`, `Planner._build_speaker_lock()`

Both the diarization path and the mouth-motion path now compute the
lock anchor as `Σ(cx × area) / Σ(area)` instead of `np.median(cxs)`.

Why it matters for your Verzuz screenshot: when Tank gestured forward
on the couch, his face_cx swung 200+ pixels. The median across the
utterance landed in the dead space *between* him and Tyrese. The
area-weighted mean treats Tank's torso-shot frames (largest face area,
camera focus) as the dominant samples and ignores transient hand-up
gestures and lean-forwards.

Verified on synthetic data: 4 small-face samples at cx=500 plus 1
huge-face sample at cx=2500. Median anchor → cx=500 (between-subjects
trap). Area-weighted → cx=2250 (correctly centered on the dominant
shot).

### Patch 11 — Intra-lock soft follow keyframes

**File:** `clipai_reframer.py`, `Planner.generate()` (safety pass 2)

When a speaker drifts within their own utterance, the safety pass now
inserts **soft** ease_in_out keyframes that follow them — at most one
per 600ms — but only if the drift exceeds 1/6 of crop width and only
targeting the **same track_id** as the lock. Lock boundaries stay
hard cuts; this only adds intra-lock follow.

In v5.0, the safety pass skipped every sample inside a lock entirely,
leaving the anchor frozen. If a speaker leaned forward halfway through
their line, they ended up off-center for the second half. v5.1 lets
them stay centered while keeping the lock's hard-cut entry/exit intact.

## Expected impact

| Metric | v5.0 expected | v5.1 expected |
|---|---|---|
| Keyframes merged by Smoother | ~25% (123/477) | ~0% for hard cuts |
| Saliency accuracy | ~88% | ~90% |
| Centering pct | ~75% | ~85% |
| Overall grade | A (~92) | A (~94) |

The bigger qualitative change: **speaker cuts feel like cuts**, not
like soft 600ms pans. And subjects who lean/gesture during their own
line stay centered.

## Verified

`/home/claude/work/clipai_reframer_v5/` smoke suite — 12 tests, all
green. Includes:

- 8 v5.0 carry-overs (diarization, margin gate, track merge, etc.)
- T9: hard cuts survive Smoother end-to-end
- T10: A→hard B→A pattern preserved (control: all-soft is dejittered)
- T11: area-weighted anchor follows big face when median would land
  between subjects
- T12: drifting speaker now produces keyframes that span 720px x range
  (was 0px in v5.0 — flattened by lock override)

## What you should see in the run log

```
[SMOOTH] Smoothed 593 → 580 keyframes (clamped 0 vel, removed 0 dupes,
         dejittered 6, merged 7, hard_cuts_preserved 35)
```

(Where v5.0 was `merged 123` and there were no hard cuts to count.)

---

## Installer hardening (Patches 12–15)

User report: "the installer doesn't work, it closes." Root cause:
silent failures throughout the install pipeline. The window opens,
something fails, the window closes, and the user has no idea what
went wrong. Fixed:

### Patch 12 — `pip_install` shows pip's actual error

**File:** `install.py`, `pip_install()`

Previously: pip fails → return False → caller prints a one-line warn →
user has no idea whether it was network, permissions, or a missing
build tool. Now: when `show_errors=True` (or env var
`CLIPAI_VERBOSE_PIP=1`), the last 800 chars of pip's stderr are
printed indented under the warning. So when pyannote fails to compile
because there's no Visual C++ build tools, the user sees that.

### Patch 13 — `install_diarization` is fully fault-tolerant

**File:** `install.py`, `install_diarization()`

The pyannote install was the most likely silent-crash point because
it pulls in heavy native deps (lightning, torchmetrics, transformers,
sentencepiece). Now wrapped in a try/except that catches anything,
prints a clear "this is OPTIONAL — that's OK!" message, and continues
to the next step. The header line was also updated to say
`OPTIONAL` so users know it's not a hard requirement.

### Patch 14 — Per-step exception isolation in `main()`

**File:** `install.py`, `main()`

Each install step is now run inside its own try/except. If one step
crashes (e.g. ultralytics failing to install), the others still run.
The crash is reported with a full traceback inline so it's visible
without re-running with extra flags.

### Patch 15 — Global crash trap + always-pause exits

**File:** `install.py`, top-level `if __name__ == '__main__':`

Anything not caught inside `main()` is caught at the top level. The
trap prints the full traceback and waits for Enter. There is now
**no path** through the installer that closes silently:

- System check fails → "Press Enter to exit"
- Step crashes → traceback printed inline, continue
- `--install-only` finishes → "Press Enter to exit"
- About to launch GUI → "Press Enter to launch the GUI"
- GUI exits non-zero → "Press Enter to close this window"
- Anything unexpected → traceback + "Press Enter to exit"

`start.bat`, `Start.cmd`, and `start.sh` were also rewritten to
delegate everything to `install.py` instead of doing their own pip
calls, so the same safety guarantees apply when launched by
double-click.

### How to retry with verbose pip output

If something still goes wrong, run with verbose pip:

**Windows (cmd):**
```cmd
set CLIPAI_VERBOSE_PIP=1
python install.py
```

**Windows (PowerShell):**
```powershell
$env:CLIPAI_VERBOSE_PIP="1"
python install.py
```

**Linux/Mac:**
```bash
CLIPAI_VERBOSE_PIP=1 python install.py
```

This will print every pip failure with up to 800 chars of pip's
stderr inline so you can see exactly which package is failing
and why.

### Skipping diarization entirely

If pyannote is consistently broken on your system, the reframer
works fine without it (mouth-motion fallback). To skip pyannote
permanently, just don't set `HF_TOKEN` — the diarization branch
won't activate, and you'll fall back to v5.0's mouth-motion lock
builder + all the v5.1 centering/snappiness fixes. Expected grade
on that path is still A− (~88-90) on dialogue content.

---

## v5.2 changes — speed + CUDA repair

### Speed (perceive 12 min → ~6 min on the Verzuz test)

**Patch 16: Fast-path face detection**
On every sample, v5.1 ran 3 detection passes (full-frame YuNet + YOLO-assisted YuNet + tiled YuNet) PLUS YOLO person detection on CPU. Most frames don't need passes 2 and 3 — they're for recovering small/occluded faces in group shots, which the average two-person interview does not have. v5.2 runs full-frame YuNet first, and skips the auxiliary passes when full-frame already returned ≥2 faces. Set env var `CLIPAI_FULL_DETECT=1` to disable fast-path for large panel content.

**Patch 17: Default sample rate 5fps → 3fps**
Reframing decisions are made per-utterance (~1-3s), not per-200ms-sample. 3fps still gives 3 samples per second of speech, which is sufficient for speaker_lock margin gates and S2 routing. Cuts perceive time by ~40%.

**Patch 18: Detection resolution 1920px → 1280px on 4K**
v5.1 bumped 4K detection res to 1920px hoping it would reduce track fragmentation. Empirically the opposite happened: 4K Verzuz content went from 74 tracks (at 1280px) to 101 tracks (at 1920px) AND took 50% longer per frame. The real fragmentation fix is the merge post-pass, not detection resolution. Reverted.

**Patch 19: Looser track-merge thresholds**
v5.1's MERGE_GAP=4000ms / POS_DIST=1.5x / SIZE=1.5x was too tight for 10-minute interviews where the same person reappears after camera cutaways. Raised to 15000ms / 2.5x / 2.0x. False merges remain unlikely because all three conditions still apply.

### CUDA repair

**Patch 20: CUDA-version mismatch detection**
faster-whisper's CTranslate2 backend is statically linked against cuBLAS 12. PyTorch installed from `download.pytorch.org/whl/cu118` ships cuBLAS 11 only. Result: transcription runs on CPU at ~10x slower with `Library cublas64_12.dll is not found` in the log. v5.2's installer detects when torch is on cu11x at startup and force-reinstalls torch+vision+audio from cu124 before any other step.

**Patch 21: Pyannote install with `--no-deps`**
Root cause of the v5.1.3 disaster: pyannote.audio's resolver upgraded torch from 2.6+cu124 → 2.7+cu118, breaking BOTH torchvision (DLL ABI) AND faster-whisper (cuBLAS 12 missing). v5.2 installs pyannote with `--no-deps` so it can't move torch out from under us, then installs pyannote's actual runtime deps explicitly.

**Patch 22: Better cuBLAS error diagnostics**
Old message blamed CPU PyTorch. Real cause is usually the cu118/cu12 mismatch. The runtime check now distinguishes "no CUDA torch" from "CUDA torch with wrong CUDA version" and prints the correct fix command for each.

---

## v5.3 changes — speaker-turn scene splitting + smarter lock override

The v5.2 run on the Verzuz clip scored B (85.96), with two visible
problems in the per-second log:

1. **Crop locked on listener for 6+ seconds** at video start (cx=2815-2830
   while talker was elsewhere). Pattern repeated at 18-21s, 55-59s, etc.
2. **42 of 43 scenes routed to S1_single_focus**. With diarization
   disabled (HF_TOKEN missing), `_has_speaker_tradeoff` rejected every
   scene's mouth-motion data as inconclusive, so even the visibly back-
   and-forth Verzuz interview ran on per-scene single-focus anchors.

Both stem from the same architectural gap: scenes are too coarse for
mid-podcast speaker turns. A 111-second scene (the Verzuz scene 7) gets
ONE anchor for the whole minute, computed as the area-weighted mean of
both speakers' positions, which lands between them. The per-utterance
speaker_lock then has to fix every keyframe individually, but its
override gate ("only override if existing keyframe is far from anchor")
declines to fire when S1's per-frame face-following has already placed
the keyframe inside the center band.

### Patch 23 — Sub-segment long scenes at speaker turn boundaries

`_segment_scenes` now splits any scene ≥15s when consecutive transcript
segments have different dominant talkers. Each sub-scene gets its own
anchor on its own speaker. The Verzuz scene 7 (47-159s) should split
into ~10-15 sub-scenes, each S1_single_focus on the correct talker.

Detection uses a new helper `_dominant_track_in_segment` — picks the
track with the most cumulative mouth motion within an utterance.
Doesn't need a margin gate because the worst case is splitting a scene
that didn't need splitting (cosmetically equivalent, still correct).

### Patch 24 — Speaker-lock override now uses track_id, not just position

Previously the lock would skip overriding a keyframe whose x-position
was already inside the center band (within crop_w/3 of the anchor).
That broke for the case where S1's per-frame face-following had
centered on the WRONG track (the scene-dominant talker, not the
current-utterance talker) at a position that happened to match the
lock's anchor band.

New helper `_kf_implicit_track_id` finds the face track each keyframe
is implicitly aiming at by matching crop center to nearest face cx
within ±500ms. The lock override now fires whenever the keyframe's
implicit track ≠ lock's track, regardless of position distance.

### Patch 25 — Adaptive margin gate at low sample density

The 1.4× margin requirement was tuned for 5fps + 5s+ utterances (=25+
samples). At 3fps + 3s utterances (= 9 samples), 1.4× is too strict
and rejects real speakers. New gate scales by sample count:

| Samples | Margin |
|---|---|
| ≥20  | 1.40× (strict, original)  |
| 10-19 | 1.25× (moderate)         |
| 5-9   | 1.15× (loose)            |
| <5   | 1.10× (very loose)        |

False locks at low margin are mitigated by patch 23 — even if a lock
points at the wrong track for a 2s utterance, the next utterance gets
its own sub-scene with its own lock and the damage is bounded.

---

## v5.4 changes — sliding-window scene splitting + off-center correction

The v5.3 changes did not fire in practice. Whisper produces only ~25
transcript segments for a 605-second video — average length 24s — and
each segment spans many speaker turns. The v5.3 splitting logic
detected the dominant track per transcript segment, but each big segment
returned the same dominant track, so nothing got split. The Verzuz
scene 7 stayed at 111 seconds.

The v5.3 score was identical to v5.2 (85.96 → 85.99). Per-second log
showed the same patterns: crop locked on listener for 6+ second windows.

### Patch 26 — Sliding-window dominant-track detection

`_segment_scenes` no longer relies on transcript segment boundaries.
Instead it slides a 3-second window in 1.5s steps over each long
(≥10s) scene, computing the dominant talker per window. When the
dominant talker changes for 2+ consecutive windows (= confirmed change,
not single-window noise), the scene is cut at the change point.

On the synthetic test (60s scene with 8s alternating speakers), this
produces 8 sub-scenes from 1 input scene. On the Verzuz video, scene 7
(47-159s) should now produce 10-15 sub-scenes, each anchored on the
correct utterance-level talker.

### Patch 27 — Pass 2 corrects off-center faces, not just out-of-crop

The v5.3 safety pass only inserted corrections when the face was
**completely outside** the crop. The "MED Best face off-center"
warnings (~50% of total problems) happen when the face is in the crop
but pushed to the edge — pass 2 ignored these.

Pass 2 now also fires when face offset > crop_w/6, inserting a soft
ease_in_out glide (350ms) to re-center on the face. Throttled to one
correction per 400ms (down from 600ms in v5.3) so the crop tracks
moving subjects more responsively.

### Patch 28 — Pass 1 tightened to center-third

Pass 1 used center-half (crop_w/4) for centering checks but the
evaluator metric uses center-third (crop_w/3). The mismatch meant
pass 1 left ~25% of frames in the outer-third unfixed. Now matches
the evaluator's threshold.

---

## v5.5 changes — InsightFace identity-based re-identification

The v5.4 log showed two persistent symptoms:
- 78 canonical tracks for what's actually a 2-person interview
- Speaker_lock builder picking the wrong "real" track ~40% of the time
  because phantom tracks at 19-20 samples were passing the 25-sample
  real-track filter

The heuristic merge in v5.x handled brief temporal gaps (same person,
same position, < 15s apart). But camera-angle changes break it: when
Tank's face moves from cx=900 (camera A) to cx=1200 (camera B) after a
cut, the position-distance threshold rejects the merge and we get a new
track id even though it's the same person.

Identity-based re-ID solves this. v5.5 adds an embedding pass after
the heuristic merge: extract a face signature for each track using
InsightFace's ArcFace model, cosine-cluster signatures, merge tracks
that share an identity regardless of where they appeared on screen.

### Patch 29 — InsightFace ArcFace track re-ID

After heuristic merge:
1. For each track with ≥30 samples, sample 5 face crops at evenly-
   spaced timestamps. Run each through ArcFace's recognition network
   (CPU, ~50ms/face via onnxruntime). Average the 512-D embeddings to
   get a per-track centroid.
2. Compute cosine similarity between all centroid pairs. Build a
   same-identity graph (edge where sim ≥ 0.50).
3. Union-find over the graph; rewrite track_ids in face_timeline so
   each connected component maps to one canonical id.

Tracks with <30 samples are NOT touched here — they keep their ids
and get filtered downstream by the real_tracks ≥25-sample threshold.
This protects against phantom tracks (toys, posters, motion-blur
ghosts) producing noisy embeddings that could falsely cluster with
real identities.

Cost: ~20-40 seconds added to perceive on a 10-min video (model
inference is on CPU). Disk: ~25MB for the buffalo_s model pack
(auto-downloads on first use to ~/.insightface/).

Failure modes covered:
- InsightFace not installed → returns immediately, no log spam
- Model download fails → logs and skips
- Per-crop embedding fails → skip that crop, continue
- VideoCapture fails → logs and skips
- <2 eligible tracks → skips (no merging possible)
- No pairs above threshold → skips

### Patch 30 — Installer adds [4b/7] step for face re-ID

`install.py` now installs `insightface>=0.7,<0.8` and `onnxruntime`
as part of the install pipeline. Independent of YOLO and pyannote so
either failure doesn't block the others.

### Expected impact on Verzuz test

- 78 canonical tracks → ~5-10 identities (Tank, Tyrese, host, audience)
- Real-track filter 21/78 → ~5-7/10 (phantoms naturally drop out)
- Speaker_lock builder picks the right person far more reliably
- Estimated grade lift: B (86) → B+/A− (88-92)
