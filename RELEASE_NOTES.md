# GrandVirtuoso Studio v5.0.0 — Studio Mastering AI Engine & Complete 34-Family Instrument Kit

**GrandVirtuoso Studio v5.0.0** introduces **Studio Mastering**, our highest-accuracy Audio-to-MIDI transcription and musical expression pipeline, alongside **MVSep Mega 53-Stem** low-VRAM orchestral sub-separation and a complete **34-family General MIDI (`0..127`) instrument kit**.

---

## Highlights in v5.0.0

### 1. New Flagship Pipeline: Studio Mastering (`--quality mastering`)
- **Neural De-Reverb Pre-Cleaning (`dereverb_and_mega.py`):** Heuristic tail-decay and stereo decorrelation detector (`estimate_reverb_ratio`) automatically gates `BS-RoFormer De-Reverb` (`roformer-model-bs-roformer-dereverb-by-anvuew-sdr-22-5050`) with a 15% dry preservation floor before stem separation, sharpening blurred attacks and drum transients without over-drying dry studio mixes.
- **Sequential Dual-AI Ensemble (`Dettato v2` + `MuScriptor 1.3B FP16` + `Transkun v2`):** Unloads each neural model before loading the next so peak VRAM stays under **6.8 GB** on 8 GB GPUs. Combines `Dettato v2` full-mix + stem boosters with `MuScriptor 1.3B` precision-first consensus (`+6` velocity confirmation, weak-ghost pruning, and silent-phrase dropout rescue) plus `Transkun v2` isolated piano transcription (with `CC64` sustain pedals) and sliced **Chroma Gap-Repair**.
- **Pack B — Low-VRAM MVSep Mega 53-Stem (`--separator mega_53`):** CPU-accumulated chunk inference (`_demix_track_cpu_accum`) sub-separates the `other` stem across 53 stem classes (saxophone, violin, cello, brass, woodwinds, synths, bells, sitar, keys, percussion) without CUDA out-of-memory errors.

### 2. Expressive MIDI Post-Processing (`expressive_midi.py`)
- **Audio-Guided Note Offset Refinement:** Compares note tails against 16 kHz STFT harmonic band decay to trim reverb phantom tails and extend genuine held notes up to the next onset.
- **Per-Track Stereo Panning (`CC10`):** Derives natural stereo pan positions (`16..112`) from L/R RMS note energy while keeping Kick/Drums and Bass centered (`64`).
- **Continuous Pitch Bend (`0xE0` via `torchfcpe` + STFT fallback):** Extracts 14-bit vibrato and pitch-slide curves cleanly on monophonic lead instruments (`EXPRESSIVE_LEAD_ROLES`).
- **Beat This! Timeline & Playability:** Preserves `Beat This!` bar-line synchronization (`muscriptor:bar_offset=`), stereo `CC7`/`CC11` mix calibration, and collision-free 15-channel + Channel 9 emission.

### 3. Complete 34-Family GM Kit, Vocals Rescue & Startup Stability
- **34-Family General MIDI Instrument Coverage (`GM 0..127`):** Expanded target specs, YourMT3+ recognizer mapping, dual-resolution `8192 / 2048` stereo-max `_HarmonicAnalyzer`, and `Rescue Solo Leads Only` (`leads-only`) default vocals mode (keeps leaked sax/violin/flute/synth leads while filtering singing vocals unless `full` is chosen).
- **System-Python GUI Startup Fix:** Keeps heavy runtime packages (`torch`, `librosa`, `mido`, `numpy`) strictly lazy-imported inside worker subprocesses so the GTK4/Adwaita app launches cleanly under system `python3`.

### 4. Verified Accuracy & VRAM Benchmarks (RTX 4060 8 GB)

| Mode / Benchmark | Runtime | Peak VRAM | TRUE Mel F1 (P / R) | TRUE Drum F1 | Expressive Controls |
|---|---:|---:|---:|---:|---|
| **Studio Ultra (9-inst Ground Truth)** | `26.54s` | `2853.6 MB` | **`0.904`** (`0.923 / 0.886`) | `0.906` | `CC10=[64, 70]` |
| **Studio Mastering (`Pack A`, `dereverb=auto`)** | `44.51s` | `5527.1 MB` | **`0.904`** (`0.923 / 0.886`) | `0.906` | `CC10=[64, 70]`, `PitchBend=10` |
| **Studio Mastering (`dereverb=on`)** | `48.10s` | `5527.1 MB` | `0.872` (`0.888 / 0.857`) | **`0.957`** | Transient sharpening |
| **Studio Mastering + Mega 53-Stem (`Pack B`)** | `52.42s` | `6739.6 MB` | **`0.904`** (`0.923 / 0.886`) | `0.906` | `CC10=[64, 70]`, `PitchBend=10` |
| **Real Song (`13 - Aoharu Band Arrange.m4a`, Mega-53)** | `157.28s` | `6739.6 MB` | **`1897` notes / `9` tracks** | `DeReverb=True` | `CC10=9`, `100.0 BPM` |

---

## Downloads & Upgrading

- **Windows 10 / 11 (Portable):** Download `GrandVirtuoso-Windows-x64.zip`, extract to a normal folder, and double-click **`GrandVirtuoso.vbs`**.
- **Linux x86_64 (AppImage):** Download `GrandVirtuoso-Linux-x86_64.AppImage`, run `chmod +x GrandVirtuoso-Linux-x86_64.AppImage && ./GrandVirtuoso-Linux-x86_64.AppImage`.
- **Upgrading Existing AI Runtimes:** Inside the app, open **Studio Tools ▾ → Get Add-ons...** and reinstall/update **Studio Mastering / Ultra + MuScriptor 1.3B** so `torchfcpe` is included in your isolated environment.
