# GrandVirtuoso Studio v4.0.0 — Studio Ultra AI Breakthrough Release

**GrandVirtuoso Studio v4.0.0** is a landmark release centered on our biggest Audio-to-MIDI accuracy leap yet: **Studio Ultra**, a ground-up hybrid multi-instrument transcription architecture that preserves full-mix pitch accuracy while eliminating piano-cover collapse and recovering distorted/clean electric guitars, basslines, synths, strings, and drums across entire songs — **with zero Hugging Face token required**.

![GrandVirtuoso Studio v4.0.0 Split Workspace](https://raw.githubusercontent.com/cauvang32/GrandVirtuoso/main/docs/images/studio-main-split.png)

---

## Highlights in v4.0.0

### 1. New Flagship Default Pipeline: Studio Ultra (`BS-RoFormer-SW` 6-Stem + Clean Full-Mix `Dettato v2`)
- **Zero Hugging Face Token Needed:** Studio Ultra installs and runs out of the box via the 1-click Setup Manager (**Studio Tools ▾ → Get Add-ons...**).
- **Stage 1 — `BS-RoFormer-SW` 6-Stem Isolation (`HTDemucs_6s` fallback):** Cleanly isolates `vocals`, `drums`, `bass`, `guitar`, `piano`, and `other`, freeing separation VRAM cleanly before Stage 2.
- **Stage 2 — Clean Full-Mix `Dettato v2` + Surgical Stem Boosters:** Runs `Dettato v2` (`Transcriber` + `EvidenceRepairer` + `Grouper` + `44.1 kHz DrumTranscriber`) directly on the **uncorrupted original mix** (preserving maximum harmonic pitch fidelity) plus novelty-checked **Surgical Bass Booster** and **Climax-Guitar Booster** passes on isolated bass and guitar stems to rescue notes masked in loud choruses and guitar solos.
- **Stage 3 — Per-Note STFT Harmonic Ownership Router (`_HarmonicAnalyzer`):** Evaluates physical harmonic energy per note across isolated stems, filters inactive stem chunks so absent instruments never hallucinate, splits guitars into **`Distorted Electric Guitar` / `Clean Electric Guitar` / `Acoustic Guitar`** via spectral brightness & flatness (`_guitar_chunk_timbres`), filters lead vocals (with an opt-in **`Include Vocals`** switch), and normalizes velocities against the mix.
- **Stage 4 — `Beat This!` Alignment, Playability & Genre Palettes:** Aligns measures cleanly to `Beat This!` tempo & downbeat markers (`muscriptor:bar_offset=`), clamps unplayable ranges, adapts 11 universal style palettes, and optionally splits Acoustic Piano into Left/Right hands.

### 2. Verified Audio-vs-MIDI Benchmark Improvements

Evaluated directly against original `.mp3` mixes across genres:

| Test Song / Clip | Pipeline | Global Chroma (Zero-Lag) | Active Bass Chroma | Key Instrument & Accuracy Wins |
|---|---|---:|---:|---|
| **Pop-Rock Ballad (Full Track, 8m41s)** | `v3.0.0` MuScriptor baseline | `0.611` | — | Electric guitar lost in climaxes; leaked `857` EP + `718` AP notes |
| **Pop-Rock Ballad (Full Track, 8m41s)** | Stem-by-stem `BS-RoFormer + Dettato` | `0.583` | — | Phase loss lowered mix pitch chroma |
| **Pop-Rock Ballad (Full Track, 8m41s)** | **`v4.0.0` Studio Ultra** | **`0.637`** | — | **`7540` notes / `7` tracks**: `1684` Distorted Guitar + `288` Clean Guitar + `2415` Drums + `653` Bass + clean intro/bridge Piano (`0` false intro drums/guitar; `5045.5 MB` peak VRAM) |
| **Pop-Rock Band Chorus (`60s` clip)** | **`v4.0.0` Studio Ultra** | `0.589` (`0.0s` lag) | `0.405` (`0.0s` lag) | Balanced Drums (`359`), Guitars (`154`), Bass (`87`), Piano (`151`), Synth Pad/Lead (`200`) |
| **Modern V-Pop / R&B Ensemble (`60s` clip)** | **`v4.0.0` Studio Ultra** | `0.540` (`0.0s` lag) | `0.428` (`0.0s` lag) | Drums (`282`), Voice (`117`), Bass (`106`), Vibraphone (`72`), Strings (`60`), Clean Guitar (`32`), Synth Lead (`22`) — **`0` fake Acoustic Piano** |
| **Orchestral / Symphonic Ensemble (`45s` clip)** | **`v4.0.0` Studio Ultra** | **`0.676`** | **`0.502`** | Strings (`606`), Synth Lead (`905`), Drums (`359`), Bass (`155`) — **`0` fake Piano** |

### 3. MuScriptor 1.3B Hybrid & Timing Fixes
- **MuScriptor + YourMT3+ Union Decoding (`ai_transcriber/muscriptor_worker.py`):** Fixed `electric_piano` leakage alongside `acoustic_piano` on `piano_absent` chunks in `_collect_union_guided` and `_recover_missed_instruments`, upgraded `HTDemucs` 6-stem isolation, and added 11 universal genre palettes (`auto`, `vpop`, `edm`, `anime`, `rock`, `orchestra`, `jazz`, `acoustic`, `vietnamese`, `east_asian`, `chiptune`) with automatic 808 sub-bass detection.
- **`bar_offset` Timing & Velocity Synchronization:** Eliminated subtle STFT/velocity drift so notes lock to the original `.mp3` audio at `0.0s` lag.

### 4. Native Guitar & Bass Tablature (TAB PDF + ASCII `.txt` + MusicXML)
- **Viterbi Fretboard Hand-Position Optimizer (`sheet_engraver/guitar_tab.py`):** Minimizes left-hand neck jumps across phrases, enforces playable 4-fret hand spans (`5` on Virtuoso), prevents string collisions in chords, and preserves tied `(string, fret)` continuity across barlines.
- **9 Built-in Guitar & Bass Tunings:** Standard Guitar (`E A D G B e`), Drop D (`D A D G B e`), Eb Half-Step Down, D Standard, `DADGAD`, Open G, 4-String Standard & Drop-D Bass, and 5-String Bass (`B E A D G`).
- **Four Output Formats:** Vector **LilyPond `\new TabStaff`** PDF (`guitar-tab`, `guitar-tab-only`, `bass-tab`, `full-score-tab`), fixed-width **Plain-Text ASCII TAB (`_TAB.txt`)**, and MusicXML with **`<string>` / `<fret>`** technical annotations compatible with MuseScore, TuxGuitar, and Guitar Pro.
- **1-Click Guitar Recording → Guitar TAB:** Transcribing solo guitar or bass with **`Also generate Sheet Music / Guitar TAB PDF`** automatically launches Guitar/Bass TAB engraving.

### 5. Redesigned AI Studio Dialog & 1-Click Runtime Installer
- **Clean Default Surface:** `Full Song — Studio Ultra (BS-RoFormer 6-Stem + Dettato v2)` is now selected first (`index 0`), with Hugging Face license/token rows hidden unless MuScriptor 1.3B is chosen.
- **Scrollable Collapsible `Advanced Settings`:** Starts collapsed with zero text truncation/ellipsization when expanded, and adds a new **`Include Vocals`** toggle.
- **Updated Setup Manager (`grandvirtuoso/asset_manager.py`):** 1-click runtime installation now provisions `muscriptor`, `dettato`, and `bs-roformer-infer` together with CUDA 12.4 / CPU auto-detection.

| Default Clean AI Studio Dialog | Expanded Advanced Settings | FL Multi-Track Lanes |
|---|---|---|
| ![AI Studio Ultra](https://raw.githubusercontent.com/cauvang32/GrandVirtuoso/main/docs/images/ai-studio-ultra.png) | ![AI Studio Ultra Advanced](https://raw.githubusercontent.com/cauvang32/GrandVirtuoso/main/docs/images/ai-studio-ultra-advanced.png) | ![FL Lanes](https://raw.githubusercontent.com/cauvang32/GrandVirtuoso/main/docs/images/studio-fl-lanes.png) |

---

## Downloads & Upgrading

- **Windows 10 / 11 (Portable):** Download `GrandVirtuoso-Windows-x64.zip`, extract to a normal folder, and double-click **`GrandVirtuoso.vbs`**.
- **Linux x86_64 (AppImage):** Download `GrandVirtuoso-Linux-x86_64.AppImage`, run `chmod +x GrandVirtuoso-Linux-x86_64.AppImage && ./GrandVirtuoso-Linux-x86_64.AppImage`.
- **Upgrading Existing AI Runtimes:** Inside the app, open **Studio Tools ▾ → Get Add-ons...** and reinstall/update the **Next-Gen Multi-Instrument Runtime** to enable **Studio Ultra** immediately.
