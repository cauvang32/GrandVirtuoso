# GrandVirtuoso Studio v4.0.0

<p align="center">
  <strong>Offline Concert Piano, FL-Style Multi-Track MIDI Workstation, VST3/CLAP Studio, AI Audio-to-MIDI &amp; Sheet Music Engraver</strong><br>
  Built natively for <strong>Windows 10/11</strong> and <strong>Linux</strong> with a C++ FluidSynth &amp; VST3/CLAP engine, 1-click Setup Manager, <strong>Studio Ultra</strong> full-song AI transcription (no Hugging Face token required), and <strong>LilyPond 2.24.4</strong> PDF engraving.
</p>

<p align="center">
  <img src="docs/images/studio-main-split.png" alt="GrandVirtuoso Studio Split View Workspace" width="100%">
</p>

---

## Table of Contents
1. [What's New in v4.0.0 — Studio Ultra AI Engine](#1-whats-new-in-v400--studio-ultra-ai-engine)
2. [Visual Tour](#2-visual-tour)
3. [Quick Start — Windows 10 / 11 (Portable, No Terminal Needed)](#3-quick-start--windows-10--11-portable-no-terminal-needed)
4. [Quick Start — Linux (AppImage)](#4-quick-start--linux-appimage)
5. [Core Capabilities](#5-core-capabilities)
6. [Using GrandVirtuoso Studio (GUI & CLI)](#6-using-grandvirtuoso-studio-gui--cli)
7. [Where Files Are Stored (Windows vs Linux)](#7-where-files-are-stored-windows-vs-linux)
8. [Building & Running From Source (Developers)](#8-building--running-from-source-developers)
9. [Verification & Creating GitHub Releases](#9-verification--creating-github-releases)
10. [Troubleshooting FAQ](#10-troubleshooting-faq)

---

## 1. What's New in v4.0.0 — Studio Ultra AI Engine

Prior full-song Audio-to-MIDI transcribers suffer from a two-sided trade-off:
- **Running neural transcription on separated stems alone** degrades pitch chroma (`0.583`) due to source-separation spectral cancellation and phase artifacts.
- **Running full-mix models without stem guidance** collapses rock, pop, and orchestral arrangements into "piano covers" and drops electric guitars during dense late-song climaxes.

**Studio Ultra (`ai_transcriber/studio_hybrid_worker.py`)** solves both problems by combining **clean full-mix transcription** with **6-stem physical STFT harmonic ownership routing**:

1. **Stage 1 — `BS-RoFormer-SW` 6-Stem Isolation** *(with `HTDemucs_6s` fallback)*:
   Separates the mix into `vocals`, `drums`, `bass`, `guitar`, `piano`, and `other`, then releases separation VRAM before transcription.
2. **Stage 2 — Clean Full-Mix `Dettato v2` + Surgical Stem Boosters**:
   Runs `Dettato v2` (`Transcriber` + `EvidenceRepairer` + `44.1 kHz DrumTranscriber`) directly on the **unseparated mix** for maximum pitch fidelity (`0.637` Global Chroma), plus novelty-checked **Surgical Bass Booster** and **Climax-Guitar Booster** passes on isolated `bass` and `guitar` stems to recover notes masked in loud choruses.
3. **Stage 3 — Per-Note Harmonic Ownership Router (`_HarmonicAnalyzer`)**:
   Evaluates every note's exact multi-harmonic STFT energy across isolated stems, gates non-active chunks so absent instruments never hallucinate, automatically separates **`Distorted Electric Guitar` / `Clean Electric Guitar` / `Acoustic Guitar`** via spectral brightness & flatness (`_guitar_chunk_timbres`), filters lead vocals (unless **`Include Vocals`** is switched ON), and calibrates dynamics against the original mix.
4. **Stage 4 — `Beat This!` Alignment, Playability & Style Palettes**:
   Locks tempos and measures to the `Beat This!` beat/downbeat grid (`muscriptor:bar_offset=`), applies physical range/polyphony constraints, adapts 11 universal genre palettes, and optionally splits Acoustic Piano into Left/Right hands.

> **No Hugging Face Token Required:** Studio Ultra works out of the box once the runtime is installed from **Studio Tools ▾ → Get Add-ons...** — Hugging Face token controls automatically stay hidden unless you switch to MuScriptor 1.3B.

### Verified Audio-vs-MIDI Benchmarks

Measured directly by comparing transcribed MIDI chroma, track separation, and timing against original `.mp3` mixes on an 8 GB consumer GPU:

| Track / Clip | Pipeline | Global Chroma (Zero-Lag) | Active Bass Chroma | Recovered Guitar / Lead Notes | Fake Piano Notes | Peak VRAM |
|---|---|---:|---:|---|---:|---:|
| **Pop-Rock Ballad (Full Track, 8m41s)** | `v3.0.0` MuScriptor baseline | `0.611` | — | Guitar dropped in climaxes | `857` EP + `718` AP leak | — |
| **Pop-Rock Ballad (Full Track, 8m41s)** | Stem-by-stem `BS-RoFormer + Dettato` | `0.583` | — | `727` Distorted + `120` Clean | Minimal | `3825.5 MB` |
| **Pop-Rock Ballad (Full Track, 8m41s)** | **`v4.0.0` Studio Ultra** | **`0.637`** | — | **`1684` Distorted + `288` Clean + `46` Acoustic** | Real intro/bridge only (`0` false intro drums/guitar) | `5045.5 MB` |
| **Pop-Rock Band Chorus (`60s` clip)** | **`v4.0.0` Studio Ultra** | `0.589` (`0.0s` lag) | `0.405` (`0.0s` lag) | `118` Distorted + `36` Clean + `87` Bass | `151` real piano (`359` drums) | `3028.8 MB` |
| **Modern V-Pop / R&B Ensemble (`60s` clip)** | **`v4.0.0` Studio Ultra** | `0.540` (`0.0s` lag) | `0.428` (`0.0s` lag) | `32` Clean Guitar + `117` Voice + `72` Vibraphone | **`0`** (`0` fake piano) | `3028.8 MB` |
| **Orchestral / Symphonic Ensemble (`45s` clip)** | **`v4.0.0` Studio Ultra** | **`0.676`** | **`0.502`** | `606` Strings + `905` Synth Lead + `155` Bass | **`0`** (`0` fake piano) | `2963.1 MB` |

---

## 2. Visual Tour

<table>
  <tr>
    <td width="50%" align="center">
      <strong>Split View: FL Multi-Track Lanes + Waterfall + Interactive Grand Piano</strong><br><br>
      <img src="docs/images/studio-main-split.png" alt="Split View with FL Lanes and Falling Waterfall">
    </td>
    <td width="50%" align="center">
      <strong>Dedicated FL Studio Multi-Track Lanes &amp; Channel Rack</strong><br><br>
      <img src="docs/images/studio-fl-lanes.png" alt="FL Studio Multi-Track Lanes View">
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <strong>AI Audio-to-MIDI Studio — Default Studio Ultra View (Clean, Zero HF Prompts)</strong><br><br>
      <img src="docs/images/ai-studio-ultra.png" alt="AI Audio-to-MIDI Studio Ultra Dialog">
    </td>
    <td width="50%" align="center">
      <strong>AI Audio-to-MIDI Studio — Expanded Advanced Settings</strong><br><br>
      <img src="docs/images/ai-studio-ultra-advanced.png" alt="AI Dialog Expanded Advanced Settings">
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <strong>1-Click Studio Assets &amp; Auto-Setup Manager</strong><br><br>
      <img src="docs/images/setup-manager.png" alt="Studio Assets and Auto-Setup Manager" width="68%">
    </td>
  </tr>
</table>

---

## 3. Quick Start — Windows 10 / 11 (Portable, No Terminal Needed)

Everything needed to open and play `.mid` / `.midi` files is pre-bundled inside `GrandVirtuoso-Windows-x64.zip` (Python runtime, GTK4 + Libadwaita, FluidSynth, WinMM low-latency audio, VST3/CLAP host, and the `MuseScore_General.sf3` General MIDI SoundFont).

### Step 1: Download & Extract
1. Go to [**GitHub Releases**](https://github.com/cauvang32/GrandVirtuoso/releases) and download **`GrandVirtuoso-Windows-x64.zip`**.
2. Right-click `GrandVirtuoso-Windows-x64.zip` → **Extract All...** and extract it to a normal folder you own (for example `C:\Users\<You>\Desktop\GrandVirtuoso` or `D:\Apps\GrandVirtuoso`).
   - Do **not** launch files directly inside the `.zip` without extracting first.

### Step 2: Launch GrandVirtuoso
- Open the extracted `GrandVirtuoso-Windows-x64` folder:
  - Double-click **`GrandVirtuoso.vbs`** to launch cleanly with **no background command-prompt window**.
  - Or double-click **`GrandVirtuoso.bat`** if you want diagnostic console logs visible.
- **If Windows Defender SmartScreen appears:** Click **More info** → **Run anyway** (unsigned open-source build).

### Step 3: 1-Click Install SoundFonts, Plugins & Studio Ultra AI Inside the App
1. Click **`Studio Tools ▾ → Get Add-ons (SoundFonts, VST, AI)...`** in the header bar.
2. Click **`Install Recommended Pack`** to fetch free Concert Piano & GM SoundFonts, **Dragonfly Reverb Suite (VST3 + CLAP)**, and **LilyPond 2.24.4**.
3. Scroll to **AI Audio-to-MIDI Engines** inside the same window and click **Download / Install** on:
   - **Next-Gen Multi-Instrument Runtime (`Studio Ultra + MuScriptor 1.3B`)** — installs PyTorch, `dettato`, `bs-roformer-infer`, and `muscriptor` into an isolated environment (automatically detects NVIDIA GPU CUDA or CPU).
   - *(Optional)* **AI Audio-to-MIDI Engine (`ai_venv`)**, **ByteDance Piano CRNN**, & **YourMT3+ MoE** for Solo Piano (`Transkun v2` / Ensemble), Cover/Arrange, and PDF Sheet Music Beat Alignment.
4. *(For MP3/M4A/FLAC decoding & 320 kbps MP3 export)* Install **FFmpeg** once from PowerShell:
   ```powershell
   winget install Gyan.FFmpeg
   ```
   *(Restart GrandVirtuoso after installing FFmpeg so `ffmpeg.exe` is on `PATH`.)*

---

## 4. Quick Start — Linux (AppImage)

The Linux AppImage bundles GrandVirtuoso, `libgrandvirtuoso_engine.so`, `libfluidsynth.so.3`, and `MuseScore_General.sf3`, while using native GTK4 + Libadwaita libraries for crisp Wayland and X11 rendering.

### Step 1: Install Required System Libraries & `ffmpeg`
- **Ubuntu / Debian / Linux Mint / Pop!_OS:**
  ```bash
  sudo apt-get update
  sudo apt-get install -y python3 python3-gi python3-gi-cairo gir1.2-gtk-4.0 gir1.2-adw-1 libpulse0 ffmpeg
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
```bash
chmod +x GrandVirtuoso-Linux-x86_64.AppImage
./GrandVirtuoso-Linux-x86_64.AppImage
```
*(If FUSE is disabled in a container/kernel, run `./GrandVirtuoso-Linux-x86_64.AppImage --appimage-extract-and-run`.)*

---

## 5. Core Capabilities

### Audio & VST3 / CLAP Mastering Engine (`engine/`)
- **Native 48 kHz C++ FluidSynth Engine**: Up to 512 polyphonic voices, 7th-order sinc interpolation, plus in-process **CLAP 1.2.10** & **VST3** instrument & FX plugin hosting (`Dragonfly Reverb`, `Surge XT`, etc.).
- **32-bit Float Studio Mastering Chain**: Sympathetic damper-pedal resonance, 3-band musical EQ, bass-anchored stereo width, 8-channel Walsh-Hadamard FDN Concert Hall Reverb, and a 5 ms look-ahead true-peak soft limiter.
- **Dual DAW & Piano Roll Workspace**: Switch seamlessly between **Split View**, **FL Lanes** (per-track mixer, solo/mute, GM instrument swapper, FL stem `.mid` export), and **Waterfall** (60 fps falling notes, sustain glow, interactive 88-key grand piano, A–B loop, offline 24-bit WAV / lossless FLAC / 320 kbps MP3 export).

### Multi-Pipeline Neural AI Audio → MIDI (`ai_transcriber/`)
- **Full Song — Studio Ultra (`studio_hybrid_worker.py`)** *(Default)*: `BS-RoFormer-SW` 6-stem isolation + clean full-mix `Dettato v2` + Per-Note Harmonic Ownership Router + Surgical Bass & Climax-Guitar Boosters + `Beat This!` grid alignment.
- **Full Song — MuScriptor 1.3B (`muscriptor_worker.py`)**: Kyutai + Mirelo 1.3B Transformer (`large` / `medium` / `small`) paired with `YourMT3+` union decoding, `HTDemucs` stem isolation, `electric_piano` + `acoustic_piano` leak prevention on non-piano sections, Auto FP16/INT8/INT4 quantization, and 11 genre palettes *(requires free HF CC BY-NC 4.0 license accept + read token)*.
- **Solo Instrument — MuScriptor 1.3B (`--mode solo-instrument`)**: Dedicated single-instrument transcription for guitars, violin, cello, sax, flute, brass, synths, vocals, drums, and traditional Vietnamese instruments (**Đàn Tranh, Sáo Trúc, Đàn Nhị, Đàn Nguyệt, Đàn Bầu, Đàn Tam Thập Lục, Đàn T'rưng**).
- **Solo Piano & Dual-AI Ensemble (`--mode solo`, `--mode ensemble`)**: **Transkun v2** + **ByteDance High-Resolution Piano CRNN** consensus with sustain pedal (`CC64`) capture.
- **Cover / Arrange to Instruments (`--mode target`)**: `YourMT3+` MoE remixing onto 18 instruments or full-song Grand Piano Cover arrangement (`--arrange`).

### Sheet Music PDF, Guitar TAB & AI OMR (`sheet_engraver/`, `pdf_omr/`)
- **MIDI → Playable Sheet Music PDF & Native Guitar/Bass TAB**: Powered by **CPJKU Beat This!** beat alignment + **LilyPond 2.24.4** with Standard / Easy / Virtuoso difficulty profiles, fingerings, dynamics, pedals, and editable MusicXML export. Includes a **Viterbi Fretboard Hand-Position Optimizer** (`sheet_engraver/guitar_tab.py`) generating **6-String Guitar Notation + TAB**, **TAB Only**, **4-String / 5-String Bass TAB**, and **Full-Score + Guitar/Bass TAB** PDFs across **9 Tunings** (Standard, Drop D, Eb, D Standard, DADGAD, Open G, 4/5-String Bass), plus plain-text **ASCII TAB (`.txt`)** and MusicXML `<string>`/`<fret>` technical tags.
- **PDF / Photo Sheet Music → MIDI (`HOMR 0.7.1`)**: Extracts printed tempo markings, Major/Minor key signatures, and time signatures at 300 DPI over ONNX Runtime GPU/CPU, outputting bar-locked MIDI + `.musicxml`.

### Recommended Studio Rig Presets

| Scenario | Concert Piano SoundFont | Orchestra / GM Bank | Force Solo Piano | VST3 / CLAP Override | Master FX Reverb |
|---|---|---|---|---|---|
| **Classical / Expressive Solo Piano** | `Salamander Grand Piano (Yamaha C5 1.2GB)` | Any | **ON** | `Off` | `Dragonfly Hall Reverb [CLAP]` |
| **Warm Ballad / Emotional / Anime Piano** | `Baldwin Monarch Grand` (or `YDP Concert Grand`) | Any | **ON** | `Off` | `Dragonfly Room Reverb [CLAP]` |
| **Anime OST / Orchestra / Game BGM** | `Salamander Grand` or `Baldwin Monarch` | `MuseScore General HQ` (or `Sonatina Orchestra`) | **OFF** | `Off` | `Dragonfly Hall Reverb [CLAP]` |
| **Pop / Rock / Electronic Full Song** | `Baldwin Monarch` or `YDP Concert Grand` | `GeneralUser GS v2.0` (or `FluidR3 GM`) | **OFF** | `Off` | `Dragonfly Plate Reverb [CLAP]` |
| **EDM / Synthwave Experimentation** | Any | Any | **OFF** | `Surge XT [CLAP]` | `Dragonfly Hall Reverb [CLAP]` |
| **Low RAM / Quick Preview** | `YDP Concert Grand` (or `MuseScore SF3`) | `MuseScore General (SF3)` | **OFF** | `Off` | `Built-in Hadamard FDN Hall` |

---

## 6. Using GrandVirtuoso Studio (GUI & CLI)

### GUI Workflow
- **Play & Arrange MIDI:** Drag & drop any `.mid` / `.midi` file onto the window (or use the **`Recent`** / **`Folders`** sidebar). Mix tracks, swap GM instruments, solo/mute channels, or export individual stems for FL Studio.
- **Transcribe MP3 / Audio → MIDI:** Click **`Studio Tools ▾ → AI MP3 / Audio → MIDI...`** (or drop an `.mp3`/`.wav`/`.flac`/`.ogg`/`.m4a` file), leave **`Studio Ultra`** selected for maximum full-song accuracy, expand **`Advanced Settings`** if you want to enable **`Include Vocals`**, change genre palette, or adjust cleanup, and click **`Transcribe Audio`**.
- **PDF Sheet / Guitar TAB ↔ MIDI:** Use **`Studio Tools ▾ → AI PDF Sheet → MIDI...`** or **`Engrave Sheet Music PDF & Guitar TAB...`**, or toggle **`Also generate Sheet Music / Guitar TAB PDF`** directly inside the AI Audio-to-MIDI Studio dialog for 1-click **Guitar Recording → Guitar TAB PDF + `.txt`**.
- **Render Studio Audio:** Click **`Studio Tools ▾ → Export Studio Audio (WAV / FLAC / MP3)...`**.

### Keyboard Shortcuts
- `Space`: Play / Pause
- `Left` / `Right`: Seek ±5s
- `Up` / `Down`: Volume ±5%
- `N` / `P`: Next / Previous track in Library
- `L`: Toggle Loop
- `Escape`: Stop / All Notes Off

### CLI Workflows (Developers & Power Users)
```bash
# 1. Flagship Studio Ultra (BS-RoFormer 6-Stem + Dettato v2 + Beat This!)
./muscriptor_venv/bin/python ai_transcriber/studio_hybrid_worker.py song.mp3 song_StudioUltra.mid \
  --device auto --style auto --playability on --clean balanced --split-hands

# Studio Ultra with lead vocals kept on their own vocal track
./muscriptor_venv/bin/python ai_transcriber/studio_hybrid_worker.py song.mp3 song_with_vocals.mid \
  --device auto --include-vocals

# 2. MuScriptor 1.3B Full-Song Hybrid / Solo Instrument
./muscriptor_venv/bin/python ai_transcriber/muscriptor_worker.py song.mp3 full_muscriptor.mid \
  --model large --mode full --stem-split auto --style auto --playability on --speed accurate
./muscriptor_venv/bin/python ai_transcriber/muscriptor_worker.py solo_guitar.mp3 guitar.mid \
  --model large --mode solo-instrument --instrument electric_guitar

# 3. Solo Piano / Transkun Ensemble / YourMT3+ Cover Arrangement
grandvirtuoso-ai song.mp3 piano_solo.mid --mode solo --device auto
grandvirtuoso-ai song.mp3 piano_cover.mid --mode target --instruments piano --arrange --device auto

# 4. PDF Sheet Music & Guitar/Bass TAB <-> MIDI
grandvirtuoso-omr sheet.pdf sheet_OMR.mid --musicxml --device auto
grandvirtuoso-sheet song.mid song_Sheet.pdf --audio song.mp3 --difficulty standard --musicxml
grandvirtuoso-sheet guitar.mid guitar_TAB.pdf --layout guitar-tab --tuning standard --ascii-tab --musicxml
grandvirtuoso-sheet song.mid band_TAB.pdf --layout full-score-tab --tuning drop_d --ascii-tab
```

---

## 7. Where Files Are Stored (Windows vs Linux)

| Asset Type | Windows User Folder | Linux User Folder |
|---|---|---|
| **In-App Downloads Root** | `%LOCALAPPDATA%\GrandVirtuoso\` | `~/.local/share/grandvirtuoso/` |
| **SoundFonts (`.sf2` / `.sf3`)** | `%LOCALAPPDATA%\GrandVirtuoso\soundfonts\`<br>Also scans `<App>\soundfonts\` & `~/Documents/SoundFonts` | `~/.local/share/grandvirtuoso/soundfonts/`<br>Also scans `~/.local/share/soundfonts`, `/usr/share/sounds/sf2`, `~/Documents/SoundFonts` |
| **VST3 / CLAP Plugins** | `%LOCALAPPDATA%\GrandVirtuoso\plugins\vst3` & `clap` | `~/.local/share/grandvirtuoso/plugins/vst3` & `clap` |
| **LilyPond 2.24.4** | `%LOCALAPPDATA%\GrandVirtuoso\vendor\lilypond\bin\lilypond.exe` | `~/.local/share/grandvirtuoso/vendor/lilypond/bin/lilypond` |
| **Next-Gen AI Runtime (`Studio Ultra + MuScriptor`)** | `%LOCALAPPDATA%\GrandVirtuoso\muscriptor_venv\` | `~/.local/share/grandvirtuoso/muscriptor_venv/` |
| **Legacy AI Runtime (`ai_venv`)** | `%LOCALAPPDATA%\GrandVirtuoso\ai_venv\` | `~/.local/share/grandvirtuoso/ai_venv/` |
| **App Settings** | `%APPDATA%\GrandVirtuoso\settings.json` | `~/.config/grandvirtuoso/settings.json` |

---

## 8. Building & Running From Source (Developers)

### Linux (Ubuntu / Debian)
```bash
git clone https://github.com/cauvang32/GrandVirtuoso.git
cd GrandVirtuoso

sudo apt-get update
sudo apt-get install -y g++ git curl wget file libfluidsynth3 libpulse0 \
  python3 python3-gi python3-gi-cairo gir1.2-gtk-4.0 gir1.2-adw-1 ffmpeg desktop-file-utils

./engine/fetch_sdks.sh
./engine/build.sh
python3 grandvirtuoso.py

# Optional: build Linux AppImage (dist/GrandVirtuoso-Linux-x86_64.AppImage)
./packaging/build_appimage.sh
```

### Windows (MSYS2 UCRT64 Shell)
1. Install [**MSYS2**](https://www.msys2.org/) and open the **`MSYS2 UCRT64`** terminal.
2. Install dependencies:
   ```bash
   pacman -Syu --noconfirm
   pacman -S --noconfirm --needed \
     git curl mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-binutils \
     mingw-w64-ucrt-x86_64-fluidsynth mingw-w64-ucrt-x86_64-gtk4 \
     mingw-w64-ucrt-x86_64-libadwaita mingw-w64-ucrt-x86_64-python \
     mingw-w64-ucrt-x86_64-python-gobject mingw-w64-ucrt-x86_64-python-cairo \
     mingw-w64-ucrt-x86_64-librsvg mingw-w64-ucrt-x86_64-adwaita-icon-theme
   ```
3. Build and run or package `dist/GrandVirtuoso-Windows-x64.zip`:
   ```bash
   git clone https://github.com/cauvang32/GrandVirtuoso.git
   cd GrandVirtuoso
   ./engine/fetch_sdks.sh
   ./engine/build_windows.sh
   python3 grandvirtuoso.py

   ./packaging/build_windows_portable.sh
   ```

---

## 9. Verification & Creating GitHub Releases

```bash
python3 tests/verify_engine.py
python3 tests/verify_v2.py
./ai_venv/bin/python tests/verify_ai_transcriber.py
./ai_venv/bin/python tests/verify_sheet_engraver.py
./omr_venv/bin/python tests/verify_pdf_omr.py
```

CI/CD via [.github/workflows/build.yml](.github/workflows/build.yml) builds `GrandVirtuoso-Linux-x86_64.AppImage` and `GrandVirtuoso-Windows-x64.zip` on every push to `main`, and publishes a full GitHub Release using `RELEASE_NOTES.md` whenever a `v*` tag is pushed:
```bash
git tag -a v4.0.0 -m "GrandVirtuoso Studio v4.0.0"
git push origin v4.0.0
```

---

## 10. Troubleshooting FAQ

- **No sound when playing MIDI:** Open **Studio Tools ▾ → Get Add-ons...**, confirm at least one SoundFont is installed, and verify **Concert Piano SoundFont** / **Orchestra & Band GM Bank** are selected in the right-hand panel.
- **Windows Defender SmartScreen warning:** Click **More info** → **Run anyway** after extracting `GrandVirtuoso-Windows-x64.zip`.
- **`AI MP3 → MIDI` says `ffmpeg` failed:** Install FFmpeg (`winget install Gyan.FFmpeg` on Windows, or `apt`/`dnf`/`pacman` `ffmpeg` on Linux) and reopen GrandVirtuoso.
- **Linux AppImage asks for `libfuse.so.2`:** Install `libfuse2` / `libfuse2t64` or run `./GrandVirtuoso-Linux-x86_64.AppImage --appimage-extract-and-run`.
- **Want lead melody/vocals transcribed too?** Expand **Advanced Settings** in the AI Audio-to-MIDI dialog and toggle **`Include Vocals`** ON.
