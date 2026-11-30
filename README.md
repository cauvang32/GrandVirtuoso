# GrandVirtuoso Studio

A studio-grade, 100% offline **Concert Piano & MIDI Player** built natively for Linux with a custom C++ audio/DSP mastering engine, multi-velocity SoundFont synthesis, and a 60fps GTK4 + Libadwaita + Cairo piano roll visualizer.

## Features
- **Native 48 kHz C++ Synthesis Engine**: Uses `libfluidsynth.so.3` with 512-voice polyphony, 7th-order sinc interpolation, and a custom 32-bit float studio mastering chain:
  - **Sympathetic String & Damper Pedal Resonance**
  - **3-Band Musical Studio EQ** (Warmth 160 Hz, Brilliance 2.8 kHz, Air 9.5 kHz)
  - **Bass-Anchored Stereo Imaging**
  - **8-Channel Walsh-Hadamard FDN Concert Hall Reverb** with Pre-Delay, Early Reflections, and High-Frequency Damping
  - **5 ms Look-Ahead True-Peak Soft Limiter** (-0.5 dBFS ceiling, zero clipping)
- **Offline Studio SoundFonts**:
  - **Salamander Grand Piano V3** (Yamaha C5 Concert Grand, 16 velocity layers)
  - **YDP Concert Grand** (Warm intimate piano)
  - **MuseScore General** (Full General MIDI orchestral & drum fallback for multi-track arrangements)
  - Hot-swap custom `.sf2` / `.sf3` files via Drag & Drop or the Studio Acoustics panel.
- **60fps Interactive Piano Visualizer**: Falling-notes waterfall with measure grid, sustain pedal glow, track color coding, and clickable/draggable 88-key grand piano keyboard.
- **Offline Studio Audio Export**: Render directly to **24-bit / 48 kHz FLAC**, **24-bit WAV**, or **320 kbps MP3** using the exact SoundFont and acoustic chain.

## Launch
```bash
grandvirtuoso
# or
python3 /home/quocanh/GrandVirtuoso/grandvirtuoso.py
```

## Keyboard Shortcuts
- `Space`: Play / Pause
- `Left` / `Right`: Seek ±5s
- `Up` / `Down`: Volume ±5%
- `N` / `P`: Next / Previous piece
- `L`: Toggle Loop
- `Escape`: Stop / All Notes Off
