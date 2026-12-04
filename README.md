# xLights Sync Studio

Self-hosted web app for **xLights** that automates beat detection, Demucs stem separation (vocals, drums, bass), Whisper word-level lyric syncing, Preston Blair phoneme generation, and `.xsq` lyric re-syncing.

## Features
- **Zero-Drift Audio:** Automatically converts uploaded MP3s to 192kbps CBR MP3.
- **Demucs Stem Separation:** Isolates vocals for cleaner lyric alignment and extracts Drum & Bass onset timing tracks.
- **Interactive Timeline:** Inspect beats and drag/resize or nudge lyric timings on a waveform before exporting.
- **New or Re-Sync Mode:** Generate a brand-new `.xsq` project or drop in an existing `.xsq` to replace only the drifting lyric track while keeping all your models and effects intact.

## Quick Start (Docker)

```bash
docker run -d \
  --name xlights-sync-studio \
  -p 8000:8000 \
  -v whisper_cache:/root/.cache/whisper \
  -v torch_cache:/root/.cache/torch \
  ghcr.io/gadget78/xlights-sync-studio:latest
