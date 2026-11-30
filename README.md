# GrandVirtuoso Studio

An offline **Concert Piano & Multi-Instrument MIDI Workstation** built natively for Linux and Windows with a C++ DSP mastering engine, **VST3 / CLAP** plugin hosting, **GPU / Integrated GPU / CPU AI Audio-to-MIDI** transcription, and a **Human-Playable Sheet Music PDF Studio** engraved with LilyPond 2.24.4.

## Key Capabilities

### 1. Studio Synthesis, VST3 / CLAP & 32-bit DSP Engine (`engine/`)
- **Native 48 kHz C++ Engine**: `libfluidsynth.so.3` / `libfluidsynth-3.dll` (512 voices, 7th-order sinc interpolation) paired with an in-process **CLAP 1.2.10** & **VST3** instrument plugin host for multi-instrument arrangements.
- **32-bit Float Studio Mastering Chain**: Sympathetic damper-pedal resonance, 3-band musical EQ, bass-anchored stereo imaging, 8-channel Walsh-Hadamard FDN Concert Hall Reverb, and a 5 ms look-ahead true-peak soft limiter.
- **Offline Studio SoundFonts & Plugins**: Pre-configured for **Salamander Grand Piano V3**, **YDP Concert Grand**, **MuseScore General**, **Surge XT**, **Odin2**, **Sforzando / Dexed**, and orchestral VST3/CLAP instruments.
- **60fps GTK4 + Libadwaita Piano Roll Visualizer**: Falling-notes waterfall, measure grid, sustain pedal glow, track colors, interactive 88-key grand piano, and lossless **24-bit WAV/FLAC** or **320 kbps MP3** export.

### 2. AI Audio → MIDI Transcriber (`ai_transcriber/`)
- **Auto Hardware Compute Profile (`--device auto`)**: Automatically adapts batch sizes, separation shifts, and backend selection across **NVIDIA GPUs (CUDA)**, **AMD GPUs (ROCm)**, **Integrated GPUs (Intel XPU / Windows DirectML / Apple MPS)**, and multi-core **CPU** based on your system's VRAM and RAM.
  - **Solo / Dual-AI Piano**: **Transkun v2** + **ByteDance High-Resolution Piano CRNN** ensemble (`--mode solo`, `--mode ensemble`).
  - **Full Song → Chosen Instrument(s) (`--mode target`, Piano Default)**: Select any target instrument subset from a 12-instrument set list (**Grand Piano**, **Electric Piano**, **Acoustic/Electric Guitar**, **Bass / Synth Bass**, **Synth Lead**, **Synth Pad**, **Strings**, **Brass**, **Winds**, **Vocals**, **Drum Kit**), with optional melodic arrangement (`--arrange`) when an instrument isn't naturally in the mix.
  - **Ultra-Studio Multi-Instrument + Vocals + Drums (`--mode multi`)**: Fine-tuned **HTDemucs_ft** 4-stem ensemble separation followed by **YourMT3+ `YPTF.MoE+Multi (PS)`** Mixture-of-Experts Transformer inference per active stem, **STFT Electronic Timbre Refinement** (`Synth Bass` / `Synth Lead`), **Acoustic Per-Note Velocity Reconstruction**, **CPJKU Beat This!** BPM tracking, and Channel 9 Drum separation.
- **Studio Cleanup & Left/Right Hand Splitting**: Removes harmonic overtones, de-blips micro-fragments, preserves drum hits, smooths sustain pedals, and assigns tracks cleanly by GM program.

### 3. Human-Playable Sheet Music PDF Studio (`sheet_engraver/`)
- **Neural Beat, Downbeat & Meter Fidelity**: Uses **CPJKU Beat This!** (`ISMIR 2024` Transformer across GPU / Integrated GPU / CPU) while preserving explicit MIDI `4/4` / `3/4` / `2/4` time signatures and key signature headers.
- **Biomechanical Playability Optimizer**:
  - **Standard** (<= 14 semitone span, up to 4 notes/hand, 16th-note grid)
  - **Easy / Sight-Reading** (<= 12 semitone span, max 2 notes/hand, 8th-note grid, fingerings)
  - **Virtuoso** (full concert chords up to 5 notes/hand)
- **Clean Readable Engraving (`LilyPond 2.24.4` + `music21`)**: Explicit MIDI key-signature priority + Krumhansl-Schmuckler fallback, **1/16 Duration Smoothing** (removes beat-overhang ties and micro-rests), **`strip_trailing_silence()`** (trims empty trailing measures), chord symbols, dynamics, sustain pedals, and **MusicXML** export.

## Usage

### Graphical Studio (`GTK4`)
```bash
grandvirtuoso
# or
python3 grandvirtuoso.py
```
- **Open MIDI**: Drag & drop `.mid`/`.midi` files, click **Open**, or **Add Folder** (starts blank by default).
- **AI Audio → MIDI**: Click **AI Transcribe** in the header bar (optionally toggle **Also generate Playable Sheet Music PDF**).
- **Sheet Music PDF**: Click **Sheet PDF** in the header bar to engrave any loaded or selected MIDI into a human-playable PDF (+ optional MusicXML).

### Command-Line Tools
```bash
# Transcribe solo piano, chosen target instrument(s), or full-band electronic/orchestral mix (Auto GPU / iGPU / CPU)
grandvirtuoso-ai song.mp3 song.mid --mode solo --device auto
grandvirtuoso-ai song.mp3 piano.mid --mode target --instruments piano --arrange --device auto
grandvirtuoso-ai electronic_song.mp3 synth_bass_drums.mid --mode target --instruments synth_lead,bass,drums --device auto
grandvirtuoso-ai electronic_song.mp3 full_multi.mid --mode multi --device auto

# Engrave playable sheet music PDF (+ editable .musicxml)
grandvirtuoso-sheet song.mid song_Sheet.pdf --difficulty standard --musicxml

# Engrave AI MIDI using Beat This! neural beat alignment from the original audio
grandvirtuoso-sheet song.mid song_Sheet.pdf --audio song.mp3 --difficulty standard --musicxml
```

### Keyboard Shortcuts (Player)
- `Space`: Play / Pause
- `Left` / `Right`: Seek ±5s
- `Up` / `Down`: Volume ±5%
- `N` / `P`: Next / Previous piece
- `L`: Toggle Loop
- `Escape`: Stop / All Notes Off

## Verification
```bash
python3 tests/verify_engine.py
python3 tests/verify_v2.py
./ai_venv/bin/python tests/verify_ai_transcriber.py
./ai_venv/bin/python tests/verify_sheet_engraver.py
```

## GitHub Builds (Linux AppImage & Windows x64)
Every push or PR to `main` automatically builds both desktop packages via GitHub Actions ([.github/workflows/build.yml](.github/workflows/build.yml)):
- **Linux x86_64 AppImage**: `GrandVirtuoso-Linux-x86_64.AppImage` (via `packaging/build_appimage.sh`)
- **Windows x64 Portable**: `GrandVirtuoso-Windows-x64.zip` with WinMM native audio, GTK4/Libadwaita, FluidSynth, & VST3/CLAP host (via `packaging/build_windows_portable.sh`)

To build locally:
```bash
# Linux AppImage
./engine/build.sh && ./packaging/build_appimage.sh

# Windows x64 Portable (inside MSYS2 UCRT64 shell)
./engine/build_windows.sh && ./packaging/build_windows_portable.sh
```

## Pushing to GitHub & Creating a Release
Large binary assets (`soundfonts/`, `plugins/`, `vendor/`, `ai_venv/`, `ai_models/`, `dist/`, compiled `.so`/`.dll`, and media/PDFs) are excluded automatically via `.gitignore`.
```bash
git remote add origin https://github.com/<your-username>/GrandVirtuoso.git
git push -u origin main

# Optional: trigger an automated GitHub Release with AppImage + Windows x64 ZIP attached
git tag v1.0.0
git push origin v1.0.0
```
