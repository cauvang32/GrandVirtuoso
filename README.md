# GrandVirtuoso Studio

An offline **Concert Piano & Multi-Instrument MIDI Workstation** built natively for **Windows 10/11** and **Linux** with a C++ FluidSynth & **VST3 / CLAP** audio engine, **1-click in-app Setup Manager** for free SoundFonts/plugins/AI tools, **Auto GPU / CPU AI Audio-to-MIDI** transcription, and a **Human-Playable Sheet Music PDF Studio** powered by LilyPond 2.24.4.

---

## Table of Contents
1. [Quick Start — Windows 10 / 11 (Portable, No Terminal Needed)](#1-quick-start--windows-10--11-portable-no-terminal-needed)
2. [Quick Start — Linux (AppImage)](#2-quick-start--linux-appimage)
3. [Key Capabilities](#3-key-capabilities)
4. [Using GrandVirtuoso Studio (GUI & CLI)](#4-using-grandvirtuoso-studio-gui--cli)
5. [Where Files Are Stored (Windows vs Linux)](#5-where-files-are-stored-windows-vs-linux)
6. [Building & Running From Source (Developers)](#6-building--running-from-source-developers)
7. [Verification & Creating GitHub Releases](#7-verification--creating-github-releases)
8. [Troubleshooting FAQ](#8-troubleshooting-faq)

---

## 1. Quick Start — Windows 10 / 11 (Portable, No Terminal Needed)

Everything needed to open and play `.mid` / `.midi` files is pre-bundled inside `GrandVirtuoso-Windows-x64.zip` (Python runtime, GTK4 + Libadwaita, FluidSynth, WinMM low-latency audio, VST3/CLAP host, and the `MuseScore_General.sf3` General MIDI SoundFont).

### Step 1: Download & Extract
1. Go to the [**GitHub Releases**](https://github.com/cauvang32/GrandVirtuoso/releases) page and download **`GrandVirtuoso-Windows-x64.zip`**.
2. Right-click `GrandVirtuoso-Windows-x64.zip` → **Extract All...** and extract it to a normal folder you own (for example `C:\Users\<You>\Desktop\GrandVirtuoso` or `D:\Apps\GrandVirtuoso`).
   - Do **not** double-click files directly inside the `.zip` without extracting first.

### Step 2: Launch GrandVirtuoso
- Open the extracted `GrandVirtuoso-Windows-x64` folder:
  - **Double-click `GrandVirtuoso.vbs`** to launch the desktop app cleanly with **no background command-prompt window**.
  - Or double-click **`GrandVirtuoso.bat`** if you want a console window open to see diagnostic logs.
- **If Windows Defender SmartScreen appears:** Click **More info** → **Run anyway** (the portable package is unsigned open-source software).

### Step 3: Download Free Studio SoundFonts, Plugins, Sheet PDF & AI (1 Click Inside the App)
You do **not** have to hunt for SoundFonts, VST plugins, or install Python manually:
1. Click **`Studio Tools ▾ → Get Add-ons (SoundFonts, VST, AI)...`** in the top header bar (or **`Download Free SoundFonts & VST3/CLAP Plugins...`** in the right-hand **VST & Banks** panel).
2. Click **`Install Recommended Pack`** to automatically download & install:
   - **YDP Concert Grand Piano** (113 MB SF2 — warm concert grand piano)
   - **MuseScore General (.sf3)** & **GeneralUser GS v2.0 (.sf2)** (full 128-instrument GM + drum banks)
   - **Dragonfly Reverb Suite (VST3 + CLAP)** (Concert Hall, Plate, Room, Early Reflections)
   - **LilyPond 2.24.4** (vector Sheet Music PDF engraver)
3. Want even richer sounds or AI MP3 → MIDI? In the same **Get Add-ons** window you can optionally click **Download** on:
   - **Salamander Grand Piano V3 (Yamaha C5 — 1.2 GB SF2)**, **FluidR3 GM (.sf2)**, **Sonatina Symphonic Orchestra (.sf2)**
   - **Surge XT 1.3.4 (VST3 + CLAP)** synthesizer & FX suite
   - **MuScriptor 1.3B Next-Gen Engine (`muscriptor-large`)** (~2.6 GB isolated runtime — Kyutai + Mirelo flagship multi-instrument & solo-instrument Transformer; requires free one-click CC BY-NC 4.0 license accept & read token on Hugging Face)
   - **AI Audio-to-MIDI Engine** (~2.2 GB — downloads standalone `uv` + Python 3.11 + PyTorch, **automatically installing CUDA 12.4 if you have an NVIDIA GPU or CPU mode otherwise** — no prior Python install required)
   - **ByteDance Piano CRNN (164 MB)** & **YourMT3+ MoE (724 MB)** neural checkpoints for maximum solo piano and multi-instrument AI accuracy.
4. *(Optional for MP3 / M4A / FLAC AI transcription & 320 kbps MP3 audio export)* Install **FFmpeg** once from PowerShell or Command Prompt:
   ```powershell
   winget install Gyan.FFmpeg
   ```
   *(Restart GrandVirtuoso after installing `winget install Gyan.FFmpeg` so `ffmpeg.exe` is on `PATH`.)*

---

## 2. Quick Start — Linux (AppImage)

The Linux AppImage bundles GrandVirtuoso, `libgrandvirtuoso_engine.so`, `libfluidsynth.so.3`, and the default `MuseScore_General.sf3` SoundFont, while using your system's native GTK4 + Libadwaita libraries for crisp Wayland/X11 rendering.

### Step 1: Install Required System Libraries & `ffmpeg`
Install GTK4, Libadwaita, PyGObject, Cairo, PulseAudio/PipeWire client, and FFmpeg once using your distro's package manager:

- **Ubuntu / Debian / Linux Mint / Pop!_OS:**
  ```bash
  sudo apt-get update
  sudo apt-get install -y python3 python3-gi python3-gi-cairo gir1.2-gtk-4.0 gir1.2-adw-1 libpulse0 ffmpeg
  # Optional if AppImage asks for libfuse2 on Ubuntu 22.04 / 24.04:
  sudo apt-get install -y libfuse2 || sudo apt-get install -y libfuse2t64
  ```
- **Fedora:**
  ```bash
  sudo dnf install -y python3 python3-gobject gtk4 libadwaita pulseaudio-libs ffmpeg fuse-libs
  ```
- **Arch Linux / Manjaro / EndeavourOS:**
  ```bash
  sudo pacman -S --needed python python-gobject gtk4 libadwaita libpulse ffmpeg fuse2
  ```

### Step 2: Download, Make Executable & Run
1. Download **`GrandVirtuoso-Linux-x86_64.AppImage`** from [**GitHub Releases**](https://github.com/cauvang32/GrandVirtuoso/releases).
2. Make it executable and launch:
   ```bash
   chmod +x GrandVirtuoso-Linux-x86_64.AppImage
   ./GrandVirtuoso-Linux-x86_64.AppImage
   ```
   *(If FUSE is unavailable in your container or kernel, run `./GrandVirtuoso-Linux-x86_64.AppImage --appimage-extract-and-run`.)*

### Step 3: Install Add-ons Inside the App
- Click **`Studio Tools ▾ → Get Add-ons (SoundFonts, VST, AI)...`** in the header bar to 1-click install **YDP Concert Grand**, **Salamander Grand Piano V3**, **GeneralUser GS**, **FluidR3 GM**, **Sonatina Symphonic Orchestra**, **Dragonfly Reverb**, **Surge XT**, **LilyPond 2.24.4**, and the **AI Audio-to-MIDI Engine** + checkpoints into `~/.local/share/grandvirtuoso/` (ready immediately without restarting).

---

## 3. Key Capabilities

### Studio Synthesis, VST3 / CLAP & 32-bit DSP Engine (`engine/`)
- **Native 48 kHz C++ Engine**: `libfluidsynth.so.3` / `libfluidsynth-3.dll` (512 voices, 7th-order sinc interpolation) paired with an in-process **CLAP 1.2.10** & **VST3** instrument & FX plugin host. Proper GM routing sends Acoustic Piano (`0..1`) to your Concert Piano bank and Electric Pianos (`2..5`) + ensemble tracks to your GM bank or custom VST3/CLAP overrides.
- **32-bit Float Studio Mastering Chain**: Sympathetic damper-pedal resonance, 3-band musical EQ, bass-anchored stereo imaging, 8-channel Walsh-Hadamard FDN Concert Hall Reverb, and a 5 ms look-ahead true-peak soft limiter.
- **60 fps GTK4 + Libadwaita Piano Roll Visualizer**: Falling-notes waterfall, measure grid, sustain pedal glow, track colors, interactive 88-key grand piano, A–B loop, tempo/transpose controls, and offline **24-bit WAV / FLAC / 320 kbps MP3** export.

### AI Audio → MIDI Transcriber (`ai_transcriber/`)
- **Full Song — MuScriptor 1.3B (`muscriptor_worker.py`)**: Kyutai + Mirelo's flagship 1.3B Transformer (`muscriptor-large`, plus `medium` 300M / `small` 100M) pretrained on 1.45M MIDIs and fine-tuned on 170,000 real recordings — more than 2× higher real-song accuracy, natural note durations, STFT-reconstructed dynamics, and automatic beat alignment. Defaults to **Clean Instrumental (`--stem-split auto` via GPU `HTDemucs_ft`)** (removes vocals/guide-melody while keeping one phase-coherent instrumental mix with zero cross-stem bleed, automatically skipping separation on pure instrumentals), **Window-Normalized Dynamic Velocities** (percentile-calibrated expression per song with pads/strings tucked cleanly below leads), **Physical Playability & Bass Range Filters (`--playability on`)** (clamping Bass to `E1–G4`, capping Distortion Guitar to 3-note power chords and Clean/Acoustic Guitar to 4-note voicings, and smoothing String/Pad repeats into legato), **11 Universal Genre Palettes (`--style`: `auto`, `vpop`, `edm`, `anime`, `rock`, `orchestra`, `jazz`, `acoustic`, `vietnamese`, `east_asian`, `chiptune` + automatic 808 sub-bass detection)**, **Accurate sequential tie-forced decoding (`--speed accurate`)**, **Auto FP16 / INT8 / INT4** precision by free GPU VRAM, and **Smart Missed-Instrument Recovery (`--recover auto`)** with exact-pitch cross-track deduplication. Requires a free [Hugging Face CC BY-NC 4.0 license accept](https://huggingface.co/MuScriptor/muscriptor-large) + Read Token (saved once in the AI Studio dialog).
- **Solo Other Instrument — MuScriptor 1.3B (`--mode solo-instrument`)**: Dedicated single-instrument transcription for non-piano MP3s (**Acoustic / Electric Guitar, Violin, Cello, Sax, Flute, Trumpet, Electric Bass, Synth Lead/Pad/Bass, Vietnamese Đàn Tranh / Sáo Trúc / Đàn Nhị / Đàn Nguyệt / Đàn Bầu / Đàn Tam Thập Lục / Đàn T'rưng, Lead Vocals, Drums**) with hard instrument-token constraint so no other instrument bleeds in.
- **Auto Hardware Compute Profile (`--device auto`)**: Automatically adapts batch sizes, separation shifts, and backend across **NVIDIA GPUs (CUDA)**, **AMD GPUs (ROCm)**, **Integrated GPUs (Intel XPU / Windows DirectML / Apple MPS)**, and multi-core **CPU** based on detected VRAM and RAM.
  - **Solo / Dual-AI Ensemble Piano (`--mode solo`, `--mode ensemble`)**: **Transkun v2** + **ByteDance High-Resolution Piano CRNN** consensus with sustain pedal (`CC64`) capture.
  - **Full Song → Auto-Detect / Chosen Instrument(s) (`--mode target`)**: Choose **`auto`** (`--instruments auto`, GUI Auto-Detect default) when you do not know which instruments are in the song to automatically detect up to **18 instruments** via **Dual-Pass Stem + Full-Mix Fusion + Transkun Gap Recovery**, OR pick **Grand Piano Cover** / any custom subset of 18 instruments (**Grand Piano**, **Electric Piano**, **Organ / Accordion**, **Bells / Mallets**, **Acoustic/Electric Guitar**, **Electric/Synth Bass**, **Strings**, **Harp / Plucked**, **Brass**, **Sax / Reeds**, **Flute / Winds**, **Synth Lead/Pad**, **Lead Vocals**, **Choir**, **Drum Kit**) with zero-silence Full-Song Cover arrangement (pass `--no-arrange` or toggle off in GUI to extract only the original stem).
  - **Ultra-Studio Multi-Instrument (`--mode multi`)**: Fine-tuned **HTDemucs_ft** 4-stem separation + **Dual-Pass Full-Mix YourMT3+ `YPTF.MoE+Multi (PS)` Fusion** + **Hybrid Sub-Bass Tracker** + **Vocals-Stem Lead Solo Preservation** (keeps Sax/Flute/Strings solos routed into the vocal stem) + **Transkun v2 Silence-Gap Recovery** + **Instrument-Aware Stutter-Stitching** + **STFT Velocity Reconstruction** + Channel 9 Drums across up to 14 melodic tracks.

### Human-Playable Sheet Music PDF Studio (`sheet_engraver/`)
- **Neural Beat, Downbeat & Meter Fidelity**: **CPJKU Beat This!** beat alignment preserving explicit MIDI time signatures (`4/4`, `3/4`, `2/4`) and key signatures.
- **Playability Profiles**: **Standard**, **Easy / Sight-Reading**, and **Virtuoso**, plus **1/16 Duration Smoothing**, **`strip_trailing_silence()`**, chord symbols, fingerings, dynamics, pedals, and **MusicXML** export via **LilyPond 2.24.4**.

### AI PDF / Image Sheet Music → MIDI (`pdf_omr/`)
- **Printed Tempo, Key & Time Signature Extraction + Two-Stage Neural OMR (`HOMR 0.7.1`)**: Extracts metronome markings (`♩ = BPM`), Major/Minor keys, and meters from PDF text & RapidOCR, renders pages at **300 DPI**, runs UNet SegNet + Polyphonic Transformer over ONNX Runtime GPU/CPU per page, and reconciles stray-page key signatures and mid-score `divisions` across multi-page scores.
- **Bar-Locked Precision Converter**: Distinguishes relative **Major vs. Minor** keys (`E Minor` vs `G Major`, etc.), aligns every measure across staves at exact canonical barlines, scales moderately overfull OMR bars proportionally, resolves cross-barline ties into sustained notes, maps printed dynamics (`pp..ff`), pedals (`CC64`), & articulations (`staccato`, `tenuto`, `accent`), and exports both Format-1 MIDI and editable `.musicxml`.

### Recommended SoundFont, GM Bank & VST Combinations (`STUDIO RIG PRESET`)
Choose a preset directly from **VST & Banks → Studio Rig Preset**, or configure manually by use case:

| Scenario | Concert Piano SoundFont | Orchestra / GM Bank | Force Solo Piano | VST3 / CLAP Override | Master FX Reverb |
|---|---|---|---|---|---|
| **Classical / Expressive Solo Piano** | `Salamander Grand Piano (Yamaha C5 1.2GB)` | Any | **ON** | `Off` | `Dragonfly Hall Reverb [CLAP]` |
| **Warm Ballad / Emotional / Anime Piano** | `Baldwin Monarch Grand` (or `YDP Concert Grand`) | Any | **ON** | `Off` | `Dragonfly Room Reverb [CLAP]` |
| **Anime OST / Orchestra / Game BGM** | `Salamander Grand` or `Baldwin Monarch` | `MuseScore General HQ` (or `Sonatina Orchestra`) | **OFF** | `Off` | `Dragonfly Hall Reverb [CLAP]` |
| **Pop / Rock / Electronic Full Song** | `Baldwin Monarch` or `YDP Concert Grand` | `GeneralUser GS v2.0` (or `FluidR3 GM`) | **OFF** | `Off` | `Dragonfly Plate Reverb [CLAP]` |
| **EDM / Synthwave Experimentation** | Any | Any | **OFF** | `Surge XT [CLAP]` (or per-track) | `Dragonfly Hall Reverb [CLAP]` |
| **Low RAM / Quick Preview** | `YDP Concert Grand` (or `MuseScore SF3`) | `MuseScore General (SF3)` | **OFF** | `Off` | `Built-in Hadamard FDN Hall` |

---

## 4. Using GrandVirtuoso Studio (GUI & CLI)

### GUI Workflow
- **Play MIDI & Persistent History:** Drag & drop any `.mid` / `.midi` file onto the window (or click **`Open MIDI`**). Opened and transcribed pieces are saved automatically in the left **`Recent`** history sidebar (switch between **`Recent`** and **`Folders`** at the top of the sidebar, remove individual entries, or click Clear History). Pick a **Studio Rig Preset** in the **VST & Banks** tab, or customize SoundFonts, VST3/CLAP overrides, Reverb presets, Humanizer, and Track Mixer controls.
- **Convert MP3/Audio → MIDI:** Click **`Studio Tools ▾ → AI MP3 / Audio → MIDI...`** (or drop an `.mp3`/`.wav`/`.flac`/`.ogg`/`.m4a` onto the window), choose Solo Piano / Target Instruments / Dual-AI Ensemble / Full-Song Multi-Instrument, and click Start.
- **Convert PDF Sheet → MIDI:** Click **`Studio Tools ▾ → AI PDF Sheet → MIDI...`** (or drop a `.pdf` sheet music file onto the window), select pages/BPM/scan enhancement, and convert directly into MIDI + editable `.musicxml`.
- **Export Sheet PDF:** Click **`Studio Tools ▾ → Engrave Sheet Music PDF...`** to render readable piano or full-score sheet music (plus optional `.musicxml`).
- **Render Studio Audio:** Click **`Studio Tools ▾ → Export Studio Audio (WAV / FLAC / MP3)...`** to render 24-bit WAV, lossless FLAC, or 320 kbps MP3.

### Keyboard Shortcuts (Player)
- `Space`: Play / Pause
- `Left` / `Right`: Seek ±5s
- `Up` / `Down`: Volume ±5%
- `N` / `P`: Next / Previous piece in Library
- `L`: Toggle Loop
- `Escape`: Stop / All Notes Off

### Command-Line Tools (when running from source or inside `ai_venv` / `omr_venv`)
```bash
# Transcribe solo piano, auto-detected full mix, chosen instrument(s), or Ultra-Studio multi-track (Auto GPU / iGPU / CPU)
grandvirtuoso-ai song.mp3 song.mid --mode solo --device auto
grandvirtuoso-ai song.mp3 auto_detected.mid --mode target --instruments auto --device auto
grandvirtuoso-ai song.mp3 piano_cover.mid --mode target --instruments piano --arrange --device auto
grandvirtuoso-ai electronic_song.mp3 synth_bass_drums.mid --mode target --instruments synth_lead,bass,drums --device auto
grandvirtuoso-ai electronic_song.mp3 full_multi.mid --mode multi --device auto

# Convert full song or solo non-piano instrument via MuScriptor 1.3B (inside muscriptor_venv)
./muscriptor_venv/bin/python ai_transcriber/muscriptor_worker.py song.mp3 full_muscriptor.mid --model large --mode full --stem-split auto --style auto --playability on --speed accurate
./muscriptor_venv/bin/python ai_transcriber/muscriptor_worker.py solo_guitar.mp3 guitar.mid --model large --mode solo-instrument --instrument acoustic_guitar

# Convert PDF or photo sheet music to bar-locked MIDI + editable MusicXML
grandvirtuoso-omr sheet.pdf sheet_OMR.mid --musicxml --device auto
grandvirtuoso-omr phone_photo.jpg sheet_OMR.mid --enhance-scan --bpm 120 --musicxml

# Engrave playable sheet music PDF (+ editable .musicxml)
grandvirtuoso-sheet song.mid song_Sheet.pdf --difficulty standard --musicxml

# Engrave AI MIDI using Beat This! neural beat alignment from original audio
grandvirtuoso-sheet song.mid song_Sheet.pdf --audio song.mp3 --difficulty standard --musicxml
```

---

## 5. Where Files Are Stored (Windows vs Linux)

All in-app downloads via **Get Add-ons** go into your per-user writable data directory (and custom files placed in standard system folders or next to the app are also auto-discovered):

| Asset Type | Windows User Folder | Linux User Folder |
|---|---|---|
| **In-App Downloads Root** | `%LOCALAPPDATA%\GrandVirtuoso\` | `~/.local/share/grandvirtuoso/` |
| **SoundFonts (`.sf2` / `.sf3`)** | `%LOCALAPPDATA%\GrandVirtuoso\soundfonts\`<br>Also scans `<App>\soundfonts\` & `~/Documents/SoundFonts` | `~/.local/share/grandvirtuoso/soundfonts/`<br>Also scans `~/.local/share/soundfonts`, `/usr/share/sounds/sf2`, `~/Documents/SoundFonts` |
| **VST3 / CLAP Plugins** | `%LOCALAPPDATA%\GrandVirtuoso\plugins\vst3` & `clap`<br>Also scans `C:\Program Files\Common Files\VST3` & `CLAP` | `~/.local/share/grandvirtuoso/plugins/vst3` & `clap`<br>Also scans `~/.vst3`, `~/.clap`, `/usr/lib/vst3`, `/usr/lib/clap` |
| **LilyPond 2.24.4** | `%LOCALAPPDATA%\GrandVirtuoso\vendor\lilypond\bin\lilypond.exe` | `~/.local/share/grandvirtuoso/vendor/lilypond/bin/lilypond` |
| **AI Runtime (`ai_venv`)** | `%LOCALAPPDATA%\GrandVirtuoso\ai_venv\` | `~/.local/share/grandvirtuoso/ai_venv/` |
| **AI Checkpoints** | `%LOCALAPPDATA%\GrandVirtuoso\ai_models\` | `~/.local/share/grandvirtuoso/ai_models/` |
| **App Settings** | `%APPDATA%\GrandVirtuoso\settings.json` | `~/.config/grandvirtuoso/settings.json` |

---

## 6. Building & Running From Source (Developers)

### Linux (Ubuntu / Debian)
```bash
git clone https://github.com/cauvang32/GrandVirtuoso.git
cd GrandVirtuoso

# 1. System build & GTK4 runtime deps
sudo apt-get update
sudo apt-get install -y g++ git curl wget file libfluidsynth3 libpulse0 \
  python3 python3-gi python3-gi-cairo gir1.2-gtk-4.0 gir1.2-adw-1 ffmpeg desktop-file-utils

# 2. Fetch CLAP 1.2.10 + Steinberg VST3 pluginterfaces and compile native engine
./engine/fetch_sdks.sh
./engine/build.sh

# 3. Launch Studio (use 'Get Add-ons' inside the GUI to fetch SoundFonts, plugins & AI)
python3 grandvirtuoso.py

# Optional: build distributable Linux AppImage (dist/GrandVirtuoso-Linux-x86_64.AppImage)
./packaging/build_appimage.sh
```

### Windows (MSYS2 UCRT64 Shell)
1. Install [**MSYS2**](https://www.msys2.org/) and open the **`MSYS2 UCRT64`** terminal (important: use **UCRT64**, not MSYS or MINGW64).
2. Install toolchain, GTK4, Libadwaita, FluidSynth, and PyGObject:
   ```bash
   pacman -Syu --noconfirm
   pacman -S --noconfirm --needed \
     git curl mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-binutils \
     mingw-w64-ucrt-x86_64-fluidsynth mingw-w64-ucrt-x86_64-gtk4 \
     mingw-w64-ucrt-x86_64-libadwaita mingw-w64-ucrt-x86_64-python \
     mingw-w64-ucrt-x86_64-python-gobject mingw-w64-ucrt-x86_64-python-cairo \
     mingw-w64-ucrt-x86_64-librsvg mingw-w64-ucrt-x86_64-adwaita-icon-theme
   ```
3. Clone, build native DLL, and run or package the portable zip:
   ```bash
   git clone https://github.com/cauvang32/GrandVirtuoso.git
   cd GrandVirtuoso
   ./engine/fetch_sdks.sh
   ./engine/build_windows.sh

   # Run directly from MSYS2 UCRT64:
   python3 grandvirtuoso.py

   # Or package self-contained dist/GrandVirtuoso-Windows-x64.zip:
   ./packaging/build_windows_portable.sh
   ```

---

## 7. Verification & Creating GitHub Releases

Run the verification suites locally:
```bash
python3 tests/verify_engine.py
python3 tests/verify_v2.py
./ai_venv/bin/python tests/verify_ai_transcriber.py
./ai_venv/bin/python tests/verify_sheet_engraver.py
./omr_venv/bin/python tests/verify_pdf_omr.py
```

CI/CD via [.github/workflows/build.yml](.github/workflows/build.yml) automatically builds `GrandVirtuoso-Linux-x86_64.AppImage` and `GrandVirtuoso-Windows-x64.zip` on every push to `main` (available under **Actions → Artifacts**), and publishes a public GitHub Release when a `v*` tag is pushed:
```bash
git tag -a v3.0.0 -m "GrandVirtuoso Studio v3.0.0"
git push origin v3.0.0
```

---

## 8. Troubleshooting FAQ

- **No sound when playing MIDI on Windows/Linux:**
  Open **Studio Tools ▾ → Get Add-ons...** and confirm at least one SoundFont is installed (`MuseScore_General.sf3` is pre-bundled in releases), then check that **Concert Piano SoundFont** and **Orchestra & Band GM Bank** in the right panel are not `"None"`.
- **Windows Defender SmartScreen warning on `GrandVirtuoso.vbs` / `.bat`:**
  Click **More info** → **Run anyway**. Ensure you extracted the `.zip` into a normal folder first.
- **`AI MP3 → MIDI` says `ffmpeg` failed or audio won't decode:**
  Install FFmpeg (`winget install Gyan.FFmpeg` on Windows, or `sudo apt install ffmpeg` / `dnf` / `pacman` on Linux) and reopen GrandVirtuoso.
- **Linux AppImage says `dlopen(): error loading libfuse.so.2`:**
  Install `libfuse2` / `libfuse2t64` (`fuse2` on Arch, `fuse-libs` on Fedora), or run with `--appimage-extract-and-run`.
- **Slow AI transcription / no NVIDIA GPU:**
  The **AI Audio-to-MIDI Engine** installer automatically detects whether `nvidia-smi` is available and configures CUDA or CPU accordingly; in `AI MP3 → MIDI`, leave Hardware set to **Auto**.
