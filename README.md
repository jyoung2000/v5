# ClipAI Reframer

Automated 16:9 → 9:16 video reframing with face tracking, audio transcription, and translation.

**v5** adds audio-based speaker diarization (pyannote.audio), track-merge
post-pass, and per-strategy quality breakdowns. See `CHANGES_v5.md` for
details. Targets ~A-grade output on dialogue/interview content.

## Quick Start

### Windows
Double-click `start.bat`

### Mac / Linux
```bash
chmod +x start.sh
./start.sh
```

### Manual (any platform)
```bash
python install.py
```

The installer checks your system, installs all dependencies, downloads face detection models, and launches the GUI. First run takes 3-10 minutes. Subsequent runs start in seconds.

## Enabling speaker diarization (recommended)

Audio-based speaker ID is the single biggest accuracy win for podcasts and
interviews. To enable it:

1. Run `python install.py` — `pyannote.audio` is installed automatically in step `[7/7]`.
2. Create a free Hugging Face account at https://huggingface.co
3. Accept the model terms at:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
4. Generate a read-token at https://huggingface.co/settings/tokens
5. Set the env var:
   - **Linux/Mac**: `export HF_TOKEN="hf_yourtokenhere"`
   - **Windows**: `setx HF_TOKEN "hf_yourtokenhere"` (then restart your shell)

Without `HF_TOKEN`, the reframer still works — it falls back to a
mouth-motion heuristic (lower accuracy on busy interview content).

## Requirements

- Python 3.10+
- FFmpeg (for export and audio playback)
- NVIDIA GPU optional (enables CUDA for faster transcription and diarization)

## Controls

| Key | Action |
|-----|--------|
| Space | Play / Pause |
| Left / Right arrow | Step one frame |
| Hold Left / Right | Scrub through video |
| Hold Down arrow | Frame-by-frame with audio |
| Double-click canvas | Fullscreen (Esc to exit) |
