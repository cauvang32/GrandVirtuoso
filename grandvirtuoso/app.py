"""GrandVirtuoso Studio v2 — GTK4 + Libadwaita Desktop App (VST3/CLAP + Lossless SoundFonts + Humanizer)."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import threading
from typing import Callable, Dict, List, Optional, Tuple

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk, Pango  # noqa: E402

from ai_transcriber.instruments import (  # noqa: E402
    INSTRUMENT_PRESETS,
    TARGET_INSTRUMENTS,
)
from ai_transcriber.mix_balance import (  # noqa: E402
    MIX_PROFILE_LABELS,
    classify_instrument_role,
    compute_auto_balance_gains,
)
from .asset_manager import (  # noqa: E402
    ASSET_CATALOG,
    get_user_data_dir,
    install_asset,
    install_recommended_pack,
    is_asset_installed,
    resolve_ai_python,
    resolve_muscriptor_python,
    resolve_omr_python,
)
from .engine_bridge import (  # noqa: E402
    ACOUSTIC_PRESETS,
    PROJECT_ROOT,
    VELOCITY_CURVES,
    DspConfig,
    EngineBridge,
    PluginEntry,
    discover_plugins,
    discover_soundfonts,
    load_user_settings,
    save_user_settings,
)
from .humanizer import HumanizeConfig, humanize_midi_events  # noqa: E402
from .midi_export import (  # noqa: E402
    export_all_tracks_midi,
    export_full_mix_midi,
    export_single_track_midi,
)
from .midi_parser import GM_INSTRUMENTS, ParsedMidi, parse_midi  # noqa: E402
from .multitrack_view import MultiTrackTimeline  # noqa: E402
from .piano_visualizer import PianoVisualizer, StereoVuMeter  # noqa: E402

STYLES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "styles.css")
AUDIO_EXTS = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus", ".aac", ".wma", ".webm")
SHEET_IMG_EXTS = (".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
AI_WORKER = os.path.join(PROJECT_ROOT, "ai_transcriber", "transcribe.py")
MUSCRIPTOR_WORKER = os.path.join(PROJECT_ROOT, "ai_transcriber", "muscriptor_worker.py")
STUDIO_HYBRID_WORKER = os.path.join(PROJECT_ROOT, "ai_transcriber", "studio_hybrid_worker.py")
SHEET_WORKER = os.path.join(PROJECT_ROOT, "sheet_engraver", "generate_sheet.py")
OMR_WORKER = os.path.join(PROJECT_ROOT, "pdf_omr", "convert_pdf.py")


def _get_ai_python() -> str:
    return resolve_ai_python() or sys.executable


def _get_omr_python() -> str:
    return resolve_omr_python() or sys.executable


def fmt_time(sec: float) -> str:
    sec = max(0, int(round(sec)))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


MAX_RECENT_FILES = 50


class LibraryEntry:
    def __init__(self, filepath: str, duration_str: str = "") -> None:
        self.filepath = os.path.realpath(filepath)
        self.filename = os.path.basename(self.filepath)
        self.title = os.path.splitext(self.filename)[0].replace("_", " ")
        self.parent_dir = os.path.basename(os.path.dirname(self.filepath))
        self.duration_str = duration_str


class GrandVirtuosoWindow(Adw.ApplicationWindow):
    def __init__(self, app: Adw.Application, initial_files: Optional[List[str]] = None) -> None:
        super().__init__(application=app, title="GrandVirtuoso Studio")
        self.add_css_class("grandvirtuoso-window")
        self.set_default_size(1420, 880)
        self.set_size_request(980, 640)

        self._settings = load_user_settings()
        self._engine = EngineBridge()

        self._piano_sfs, self._gm_sfs = discover_soundfonts()
        self._active_piano_sf = self._choose_initial_sf(self._piano_sfs, "piano_soundfont")
        self._active_gm_sf = self._choose_initial_sf(self._gm_sfs, "gm_soundfont")
        self._engine.load_soundfonts(self._active_gm_sf, self._active_piano_sf)

        self._force_piano = bool(self._settings.get("force_piano", False))
        self._engine.set_force_piano(self._force_piano)

        self._inst_plugins, self._fx_plugins = discover_plugins(self._engine)
        self._active_master_fx: Optional[Tuple[str, int]] = None
        self._active_global_inst: Optional[Tuple[str, int]] = None
        self._track_plugins: Dict[int, Tuple[str, int]] = {}

        preset_name = self._settings.get("preset", "Concert Hall (Carnegie)")
        if preset_name not in ACOUSTIC_PRESETS:
            preset_name = "Concert Hall (Carnegie)"
        self._current_preset = preset_name
        self._dsp_cfg = DspConfig(**vars(ACOUSTIC_PRESETS[preset_name]))
        self._load_saved_dsp_overrides()
        self._engine.set_dsp_config(self._dsp_cfg)

        self._humanize_cfg = HumanizeConfig()
        self._load_saved_humanizer()

        self._library: List[LibraryEntry] = []
        self._recent_entries: List[LibraryEntry] = []
        self._folder_entries: List[LibraryEntry] = []
        self._recent_files: List[str] = []
        self._recent_meta: Dict[str, str] = {}
        self._midi_folders: List[str] = []
        self._sidebar_mode: str = "recent"
        self._filtered_indices: List[int] = []
        self._current_song_idx: int = -1
        self._current_song_path: Optional[str] = None
        self._current_midi: Optional[ParsedMidi] = None
        self._loop_enabled = False
        self._shuffle_enabled = False
        self._ab_a: Optional[float] = None
        self._ab_b: Optional[float] = None
        self._tempo_scale = 1.0
        self._transpose = 0
        self._muted_tracks: set[int] = set()
        self._solo_tracks: set[int] = set()
        self._track_gains: Dict[int, float] = {}
        self._track_programs: Dict[int, int] = {}
        self._selected_track: Optional[int] = None
        self._view_mode: str = "split"
        self._track_card_widgets: Dict[int, dict] = {}

        self._updating_ui = False
        self._slider_updaters: Dict[str, Tuple[Gtk.Scale, Gtk.Label, Callable[[float], str]]] = {}

        # Load saved history & folders BEFORE _build_ui() / _init_default_master_fx(),
        # because initializing dropdown defaults triggers _save_settings().
        self._load_saved_recent_history()
        folders = self._settings.get("folders", [])
        if not isinstance(folders, list):
            folders = []
        self._midi_folders = [os.path.realpath(f) for f in folders if isinstance(f, str) and os.path.isdir(f)]

        self._build_ui()
        self._apply_dsp_to_sliders()
        self._init_default_master_fx()
        self._setup_dnd()
        self._setup_shortcuts()

        # Start blank by default unless user previously opened MIDIs, added folders, or passed CLI files
        self._rescan_library()

        if initial_files:
            self.open_external_files(initial_files)

        self._timer_id = GLib.timeout_add(16, self._on_ui_tick)
        self.connect("close-request", self._on_close_request)

    def _load_saved_recent_history(self) -> None:
        raw_recent = self._settings.get("recent_files", [])
        raw_meta = self._settings.get("recent_meta", {})
        if isinstance(raw_meta, dict):
            self._recent_meta = {
                os.path.realpath(k): v
                for k, v in raw_meta.items()
                if isinstance(k, str) and isinstance(v, str)
            }
        seen = set()
        cleaned: List[str] = []
        if isinstance(raw_recent, list):
            for p in raw_recent:
                if not isinstance(p, str):
                    continue
                rp = os.path.realpath(p)
                if rp in seen:
                    continue
                if rp.lower().endswith((".mid", ".midi")) and os.path.isfile(rp):
                    seen.add(rp)
                    cleaned.append(rp)
                    if len(cleaned) >= MAX_RECENT_FILES:
                        break
        self._recent_files = cleaned
        self._rebuild_recent_entries()

    @staticmethod
    def _choose_initial_sf(choices: List[Tuple[str, str]], key: str) -> str:
        # Respect saved preference if valid
        saved = load_user_settings().get(key, "")
        if saved and os.path.isfile(saved):
            return saved
        return choices[0][1] if choices else ""

    def _load_saved_dsp_overrides(self) -> None:
        saved = self._settings.get("dsp")
        if isinstance(saved, dict):
            for k, v in saved.items():
                if hasattr(self._dsp_cfg, k):
                    setattr(self._dsp_cfg, k, v)

    def _load_saved_humanizer(self) -> None:
        saved = self._settings.get("humanizer")
        if isinstance(saved, dict):
            for k, v in saved.items():
                if hasattr(self._humanize_cfg, k):
                    setattr(self._humanize_cfg, k, v)

    def _save_settings(self) -> None:
        self._settings["piano_soundfont"] = self._active_piano_sf
        self._settings["gm_soundfont"] = self._active_gm_sf
        self._settings["force_piano"] = self._force_piano
        self._settings["preset"] = self._current_preset
        self._settings["folders"] = self._midi_folders
        self._settings["recent_files"] = self._recent_files[:MAX_RECENT_FILES]
        self._settings["recent_meta"] = {
            p: self._recent_meta[p] for p in self._recent_files if p in self._recent_meta
        }
        self._settings["dsp"] = vars(self._dsp_cfg)
        self._settings["humanizer"] = vars(self._humanize_cfg)
        if self._active_master_fx:
            self._settings["master_fx"] = {
                "path": self._active_master_fx[0],
                "index": self._active_master_fx[1],
            }
        else:
            self._settings["master_fx"] = None
        try:
            save_user_settings(self._settings)
        except Exception:
            pass

    def _toast(self, msg: str, timeout: int = 3) -> None:
        toast = Adw.Toast.new(msg)
        toast.set_timeout(timeout)
        self._toast_overlay.add_toast(toast)

    # ------------------------------------------------------------------ UI Construction
    def _register_window_actions(self) -> None:
        action_specs: List[Tuple[str, Callable[[], None]]] = [
            ("ai-audio", lambda: self._open_ai_transcriber_dialog()),
            ("pdf-omr", lambda: self._open_pdf_omr_dialog()),
            ("sheet-pdf", lambda: self._open_sheet_pdf_dialog()),
            ("export-audio", lambda: self._on_export_clicked(None)),
            ("export-stems-midi", lambda: self._on_export_all_tracks_midi()),
            ("export-mix-midi", lambda: self._on_export_full_mix_midi()),
            ("assets-manager", lambda: self._open_assets_manager_dialog()),
            ("add-folder", lambda: self._on_add_folder_clicked(None)),
            ("load-sf", lambda: self._on_load_custom_sf_clicked(None)),
            ("load-plugin", lambda: self._on_load_custom_plugin_clicked(None)),
        ]
        for name, cb in action_specs:
            act = Gio.SimpleAction.new(name, None)
            act.connect("activate", lambda _a, _p, fn=cb: fn())
            self.add_action(act)

    def _build_studio_tools_menu(self) -> Gio.Menu:
        menu = Gio.Menu()

        sec_ai = Gio.Menu()
        sec_ai.append("AI MP3 / Audio → MIDI...", "win.ai-audio")
        sec_ai.append("AI PDF Sheet → MIDI...", "win.pdf-omr")
        sec_ai.append("Engrave Sheet Music PDF & Guitar TAB...", "win.sheet-pdf")
        menu.append_section("AI & Sheet Music", sec_ai)

        sec_export = Gio.Menu()
        sec_export.append("Export Studio Audio (WAV / FLAC / MP3)...", "win.export-audio")
        sec_export.append("Export All Separated Tracks (FL Studio Folder)...", "win.export-stems-midi")
        sec_export.append("Save Customized Mix as MIDI...", "win.export-mix-midi")
        menu.append_section("Audio & Stem Export", sec_export)

        sec_addons = Gio.Menu()
        sec_addons.append("Get Add-ons (SoundFonts, VST, AI)...", "win.assets-manager")
        sec_addons.append("Add MIDI Folder...", "win.add-folder")
        sec_addons.append("Load SoundFont (.sf2 / .sf3)...", "win.load-sf")
        sec_addons.append("Load VST3 / CLAP Plugin...", "win.load-plugin")
        menu.append_section("Add-ons & Files", sec_addons)

        return menu

    def _build_ui(self) -> None:
        self._register_window_actions()

        self._toast_overlay = Adw.ToastOverlay()
        self.set_content(self._toast_overlay)

        toolbar_view = Adw.ToolbarView()
        self._toast_overlay.set_child(toolbar_view)

        header = Adw.HeaderBar()
        header.add_css_class("gv-header")
        toolbar_view.add_top_bar(header)

        self._lib_toggle = Gtk.ToggleButton(icon_name="sidebar-show-symbolic", active=True)
        self._lib_toggle.set_tooltip_text("Toggle Recent History & Folders")
        self._lib_toggle.connect("toggled", lambda b: self._lib_box.set_visible(b.get_active()))
        header.pack_start(self._lib_toggle)

        brand_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        brand_icon = Gtk.Image.new_from_icon_name("audio-x-generic-symbolic")
        brand_icon.set_pixel_size(18)
        brand_lbl = Gtk.Label(label="GrandVirtuoso")
        brand_lbl.add_css_class("gv-brand-title")
        brand_box.append(brand_icon)
        brand_box.append(brand_lbl)
        header.pack_start(brand_box)

        now_pill = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        now_pill.add_css_class("gv-now-pill")
        self._now_title_lbl = Gtk.Label(label="No MIDI loaded — Open or drop .mid, .mp3, or .pdf")
        self._now_title_lbl.add_css_class("gv-now-title")
        self._now_title_lbl.set_ellipsize(Pango.EllipsizeMode.END)
        self._now_title_lbl.set_max_width_chars(52)
        self._now_badge_lbl = Gtk.Label(label=self._short_sf_name(self._active_piano_sf))
        self._now_badge_lbl.add_css_class("gv-now-badge")
        now_pill.append(self._now_title_lbl)
        now_pill.append(self._now_badge_lbl)
        header.set_title_widget(now_pill)

        self._insp_toggle = Gtk.ToggleButton(icon_name="preferences-other-symbolic", active=True)
        self._insp_toggle.set_tooltip_text("Toggle VST Plugins, Acoustics & Track Mixer")
        self._insp_toggle.connect("toggled", lambda b: self._inspector_box.set_visible(b.get_active()))
        header.pack_end(self._insp_toggle)

        self._tools_menu_btn = Gtk.MenuButton()
        self._tools_menu_btn.set_label("Studio Tools")
        self._tools_menu_btn.add_css_class("suggested-action")
        self._tools_menu_btn.set_tooltip_text("AI Transcription, PDF Sheet Music, Audio Export & Add-ons")
        self._tools_menu_btn.set_menu_model(self._build_studio_tools_menu())
        header.pack_end(self._tools_menu_btn)

        open_btn = Gtk.Button(label="Open MIDI")
        open_btn.set_tooltip_text("Open MIDI file (or drag & drop .mid, .mp3, .pdf)")
        open_btn.connect("clicked", self._on_open_midi_clicked)
        header.pack_end(open_btn)

        outer_vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        toolbar_view.set_content(outer_vbox)

        main_hbox = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        main_hbox.set_vexpand(True)
        outer_vbox.append(main_hbox)

        self._lib_box = self._build_library_sidebar()
        main_hbox.append(self._lib_box)

        center_vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        center_vbox.set_hexpand(True)
        center_vbox.set_vexpand(True)
        main_hbox.append(center_vbox)

        self._multitrack = MultiTrackTimeline(
            on_seek=self._on_timeline_seek,
            on_toggle_mute=self._toggle_track_mute,
            on_toggle_solo=self._toggle_track_solo,
            on_set_gain=self._set_track_gain,
            on_select_track=self._select_track,
            on_reset_mix=self._reset_track_mix,
            on_export_all_tracks=self._on_export_all_tracks_midi,
            on_auto_balance=self._on_auto_balance_mix,
            on_save_mixed_midi=self._on_export_full_mix_midi,
        )
        self._visualizer = PianoVisualizer(
            on_note_on=self._engine.live_note_on,
            on_note_off=self._engine.live_note_off,
        )

        self._center_paned = Gtk.Paned(orientation=Gtk.Orientation.VERTICAL)
        self._center_paned.set_hexpand(True)
        self._center_paned.set_vexpand(True)
        self._center_paned.set_resize_start_child(True)
        self._center_paned.set_resize_end_child(True)
        self._center_paned.set_shrink_start_child(False)
        self._center_paned.set_shrink_end_child(False)
        self._center_paned.set_position(320)
        self._center_paned.set_start_child(self._multitrack)
        self._center_paned.set_end_child(self._visualizer)

        center_vbox.append(self._center_paned)
        center_vbox.append(self._build_info_strip())
        self._set_view_mode("split")

        self._inspector_box = self._build_inspector_panel()
        main_hbox.append(self._inspector_box)

        outer_vbox.append(self._build_transport_bar())

    def _build_library_sidebar(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        box.add_css_class("gv-sidebar")
        box.set_size_request(268, -1)

        mode_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        mode_box.add_css_class("linked")
        mode_box.add_css_class("gv-sidebar-switcher")
        mode_box.set_homogeneous(True)
        mode_box.set_margin_top(10)
        mode_box.set_margin_start(10)
        mode_box.set_margin_end(10)

        self._tab_recent_btn = Gtk.ToggleButton(label="Recent", active=True)
        self._tab_recent_btn.set_tooltip_text("Previously opened, dropped, or transcribed MIDI files")
        self._tab_folders_btn = Gtk.ToggleButton(label="Folders")
        self._tab_folders_btn.set_group(self._tab_recent_btn)
        self._tab_folders_btn.set_tooltip_text("MIDI files scanned from added library folders")
        self._tab_recent_btn.connect("toggled", self._on_sidebar_mode_toggled)
        self._tab_folders_btn.connect("toggled", self._on_sidebar_mode_toggled)
        mode_box.append(self._tab_recent_btn)
        mode_box.append(self._tab_folders_btn)
        box.append(mode_box)

        top_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)
        top_row.set_margin_top(2)
        top_row.set_margin_start(10)
        top_row.set_margin_end(10)
        self._lib_section_lbl = Gtk.Label(label="RECENT HISTORY")
        self._lib_section_lbl.add_css_class("gv-section-label")
        self._lib_section_lbl.set_hexpand(True)
        self._lib_section_lbl.set_halign(Gtk.Align.START)
        top_row.append(self._lib_section_lbl)

        self._lib_count_lbl = Gtk.Label(label="0")
        self._lib_count_lbl.add_css_class("gv-song-meta")
        top_row.append(self._lib_count_lbl)

        self._clear_history_btn = Gtk.Button(icon_name="edit-clear-all-symbolic")
        self._clear_history_btn.add_css_class("flat")
        self._clear_history_btn.set_tooltip_text("Clear recent MIDI history")
        self._clear_history_btn.set_sensitive(False)
        self._clear_history_btn.connect("clicked", self._on_clear_history_clicked)
        top_row.append(self._clear_history_btn)

        add_folder_btn = Gtk.Button(icon_name="folder-new-symbolic")
        add_folder_btn.add_css_class("flat")
        add_folder_btn.set_tooltip_text("Add MIDI Folder")
        add_folder_btn.connect("clicked", self._on_add_folder_clicked)
        top_row.append(add_folder_btn)
        box.append(top_row)

        self._search_entry = Gtk.SearchEntry()
        self._search_entry.set_placeholder_text("Search history...")
        self._search_entry.set_margin_start(10)
        self._search_entry.set_margin_end(10)
        self._search_entry.connect("search-changed", lambda _e: self._rebuild_library_list())
        box.append(self._search_entry)

        scroll = Gtk.ScrolledWindow()
        scroll.set_vexpand(True)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        box.append(scroll)

        self._lib_listbox = Gtk.ListBox()
        self._lib_listbox.add_css_class("gv-library-list")
        self._lib_listbox.set_selection_mode(Gtk.SelectionMode.NONE)
        self._lib_listbox.connect("row-activated", self._on_library_row_activated)
        self._lib_placeholder = Gtk.Label(
            label="No recent MIDI files yet\nOpen or drop .mid, .mp3, or .pdf"
        )
        self._lib_placeholder.add_css_class("gv-song-meta")
        self._lib_placeholder.set_justify(Gtk.Justification.CENTER)
        self._lib_placeholder.set_margin_top(28)
        self._lib_placeholder.set_margin_bottom(28)
        self._lib_placeholder.set_margin_start(12)
        self._lib_placeholder.set_margin_end(12)
        self._lib_listbox.set_placeholder(self._lib_placeholder)
        scroll.set_child(self._lib_listbox)
        return box

    def _build_info_strip(self) -> Gtk.Widget:
        strip = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        strip.add_css_class("gv-info-strip")

        self._bpm_pill = Gtk.Label(label="120 BPM")
        self._bpm_pill.add_css_class("gv-stat-pill")
        self._ts_pill = Gtk.Label(label="4/4")
        self._ts_pill.add_css_class("gv-stat-pill")
        self._voices_pill = Gtk.Label(label="Voices: 0 / 512")
        self._voices_pill.add_css_class("gv-stat-pill")
        self._pedal_pill = Gtk.Label(label="DAMPER PEDAL")
        self._pedal_pill.add_css_class("gv-stat-pill")
        self._human_pill = Gtk.Label(label="VIRTUOSO")
        self._human_pill.add_css_class("gv-stat-pill")
        self._human_pill.set_visible(self._humanize_cfg.enabled)
        self._transpose_pill = Gtk.Label(label="0 st")
        self._transpose_pill.add_css_class("gv-stat-pill")
        self._transpose_pill.set_visible(False)

        strip.append(self._bpm_pill)
        strip.append(self._ts_pill)
        strip.append(self._voices_pill)
        strip.append(self._pedal_pill)
        strip.append(self._human_pill)
        strip.append(self._transpose_pill)

        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        strip.append(spacer)

        view_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        view_box.add_css_class("linked")
        view_box.add_css_class("gv-view-switcher")
        self._view_split_btn = Gtk.ToggleButton(label="Split View", active=True)
        self._view_split_btn.set_tooltip_text("FL Studio Instrument Lanes + Falling Piano Waterfall")
        self._view_mt_btn = Gtk.ToggleButton(label="FL Lanes")
        self._view_mt_btn.set_group(self._view_split_btn)
        self._view_mt_btn.set_tooltip_text("Full FL Studio Multi-Track Instrument Lanes")
        self._view_wf_btn = Gtk.ToggleButton(label="Waterfall")
        self._view_wf_btn.set_group(self._view_split_btn)
        self._view_wf_btn.set_tooltip_text("Classic Piano Waterfall Only")

        self._view_split_btn.connect("toggled", self._on_view_mode_btn, "split")
        self._view_mt_btn.connect("toggled", self._on_view_mode_btn, "multitrack")
        self._view_wf_btn.connect("toggled", self._on_view_mode_btn, "waterfall")

        view_box.append(self._view_split_btn)
        view_box.append(self._view_mt_btn)
        view_box.append(self._view_wf_btn)
        strip.append(view_box)

        hint = Gtk.Label(label="Click keys to audition")
        hint.add_css_class("gv-song-meta")
        strip.append(hint)

        self._vu_meter = StereoVuMeter()
        strip.append(self._vu_meter)
        return strip

    def _build_inspector_panel(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        box.add_css_class("gv-inspector")
        box.set_size_request(350, -1)

        stack = Gtk.Stack()
        stack.set_vexpand(True)
        stack.set_transition_type(Gtk.StackTransitionType.SLIDE_LEFT_RIGHT)

        switcher = Gtk.StackSwitcher()
        switcher.set_stack(stack)
        switcher.set_halign(Gtk.Align.CENTER)
        switcher.set_margin_top(8)
        switcher.set_margin_bottom(2)
        box.append(switcher)
        box.append(stack)

        stack.add_titled(self._build_vst_banks_tab(), "vst", "VST & Banks")
        stack.add_titled(self._build_humanize_space_tab(), "space", "Humanize & EQ")
        stack.add_titled(self._build_tracks_tab(), "tracks", "Tracks")
        self._inspector_stack = stack
        return box

    def _build_vst_banks_tab(self) -> Gtk.Widget:
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)

        vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        vbox.set_margin_top(8)
        vbox.set_margin_bottom(14)
        vbox.set_margin_start(12)
        vbox.set_margin_end(12)
        scroll.set_child(vbox)

        # 0. 1-Click Studio Rig Preset
        rig_hdr = Gtk.Label(label="STUDIO RIG PRESET (RECOMMENDED COMBOS)")
        rig_hdr.add_css_class("gv-section-label")
        rig_hdr.set_halign(Gtk.Align.START)
        vbox.append(rig_hdr)

        self._rig_preset_names = [
            "Custom / Manual",
            "Solo Concert Piano (Salamander / Baldwin + Hall)",
            "Warm Intimate / Ballad Piano (Baldwin / YDP + Room)",
            "Full Orchestra & Anime OST (Piano + MuseScore HQ)",
            "Pop / Rock / Electronic Band (Piano + GeneralUser GS)",
            "Electronic Synth Showcase (Surge XT VST/CLAP)",
            "Lightweight / Fast Laptop (YDP + MuseScore SF3)",
        ]
        self._rig_dd = Gtk.DropDown.new_from_strings(self._rig_preset_names)
        self._rig_dd.connect("notify::selected", self._on_rig_preset_selected)
        vbox.append(self._rig_dd)

        vbox.append(Gtk.Separator())

        # 1. Concert Piano SoundFont
        hdr1 = Gtk.Label(label="CONCERT PIANO SOUNDFONT")
        hdr1.add_css_class("gv-section-label")
        hdr1.set_halign(Gtk.Align.START)
        vbox.append(hdr1)

        self._piano_sf_names = [n for n, _ in self._piano_sfs]
        self._piano_sf_paths = [p for _, p in self._piano_sfs]
        self._piano_sf_dd = Gtk.DropDown.new_from_strings(self._piano_sf_names or ["None"])
        if self._active_piano_sf in self._piano_sf_paths:
            self._piano_sf_dd.set_selected(self._piano_sf_paths.index(self._active_piano_sf))
        self._piano_sf_dd.connect("notify::selected", self._on_piano_sf_selected)
        vbox.append(self._piano_sf_dd)

        # 2. Orchestra / GM Bank
        hdr2 = Gtk.Label(label="ORCHESTRA & BAND GM BANK")
        hdr2.add_css_class("gv-section-label")
        hdr2.set_halign(Gtk.Align.START)
        vbox.append(hdr2)

        self._gm_sf_names = [n for n, _ in self._gm_sfs]
        self._gm_sf_paths = [p for _, p in self._gm_sfs]
        self._gm_sf_dd = Gtk.DropDown.new_from_strings(self._gm_sf_names or ["None"])
        if self._active_gm_sf in self._gm_sf_paths:
            self._gm_sf_dd.set_selected(self._gm_sf_paths.index(self._active_gm_sf))
        self._gm_sf_dd.connect("notify::selected", self._on_gm_sf_selected)
        vbox.append(self._gm_sf_dd)

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        custom_sf_btn = Gtk.Button(label="Load .sf2/.sf3...")
        custom_sf_btn.set_hexpand(True)
        custom_sf_btn.connect("clicked", self._on_load_custom_sf_clicked)
        custom_plug_btn = Gtk.Button(label="Load .vst3/.clap...")
        custom_plug_btn.set_hexpand(True)
        custom_plug_btn.connect("clicked", self._on_load_custom_plugin_clicked)
        btn_row.append(custom_sf_btn)
        btn_row.append(custom_plug_btn)
        vbox.append(btn_row)

        dl_assets_btn = Gtk.Button(label="Download Free SoundFonts & VST3/CLAP Plugins...")
        dl_assets_btn.add_css_class("suggested-action")
        dl_assets_btn.connect("clicked", lambda _b: self._open_assets_manager_dialog())
        vbox.append(dl_assets_btn)

        force_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        force_lbl = Gtk.Label(label="Force Solo Grand Piano")
        force_lbl.set_tooltip_text("Play all melodic tracks on the Concert Piano instead of GM instruments")
        force_lbl.set_hexpand(True)
        force_lbl.set_halign(Gtk.Align.START)
        self._force_switch = Gtk.Switch(active=self._force_piano)
        self._force_switch.connect("notify::active", self._on_force_piano_toggled)
        force_row.append(force_lbl)
        force_row.append(self._force_switch)
        vbox.append(force_row)

        vbox.append(Gtk.Separator())

        # 3. Global VST3 / CLAP Instrument Override
        hdr3 = Gtk.Label(label="VST3 / CLAP INSTRUMENT OVERRIDE")
        hdr3.add_css_class("gv-section-label")
        hdr3.set_halign(Gtk.Align.START)
        vbox.append(hdr3)

        self._inst_dd = Gtk.DropDown.new_from_strings(
            ["Off — Use Studio SoundFonts"] + [p.display_name for p in self._inst_plugins]
        )
        self._inst_dd.connect("notify::selected", self._on_global_inst_selected)
        vbox.append(self._inst_dd)

        vbox.append(Gtk.Separator())

        # 4. Master Studio FX Plugin (VST3 / CLAP)
        hdr4 = Gtk.Label(label="MASTER STUDIO VST3 / CLAP FX")
        hdr4.add_css_class("gv-section-label")
        hdr4.set_halign(Gtk.Align.START)
        vbox.append(hdr4)

        self._fx_dd = Gtk.DropDown.new_from_strings(
            ["Built-in Hadamard FDN Hall"] + [p.display_name for p in self._fx_plugins]
        )
        self._fx_dd.connect("notify::selected", self._on_master_fx_selected)
        vbox.append(self._fx_dd)

        self._fx_params_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        vbox.append(self._fx_params_box)
        return scroll

    def _build_humanize_space_tab(self) -> Gtk.Widget:
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)

        vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        vbox.set_margin_top(8)
        vbox.set_margin_bottom(14)
        vbox.set_margin_start(12)
        vbox.set_margin_end(12)
        scroll.set_child(vbox)

        # Virtuoso Human Pianist Engine
        hum_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        hum_lbl = Gtk.Label(label="VIRTUOSO HUMAN PIANIST")
        hum_lbl.add_css_class("gv-section-label")
        hum_lbl.set_hexpand(True)
        hum_lbl.set_halign(Gtk.Align.START)
        self._hum_switch = Gtk.Switch(active=self._humanize_cfg.enabled)
        self._hum_switch.connect("notify::active", self._on_humanize_toggled)
        hum_row.append(hum_lbl)
        hum_row.append(self._hum_switch)
        vbox.append(hum_row)

        self._add_hum_slider(vbox, "amount", "Human Feel & Chord Roll", 0.0, 1.0, 0.02, lambda v: f"{int(round(v * 100))}%")
        self._add_hum_slider(vbox, "melody_voicing", "Melody Voicing", 0.0, 1.0, 0.02, lambda v: f"{int(round(v * 100))}%")
        self._add_hum_slider(vbox, "legato_amount", "Legato Overlap", 0.0, 1.0, 0.02, lambda v: f"{int(round(v * 100))}%")

        pedal_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        pedal_lbl = Gtk.Label(label="Smart Auto-Pedal")
        pedal_lbl.add_css_class("gv-slider-label")
        pedal_lbl.set_hexpand(True)
        pedal_lbl.set_halign(Gtk.Align.START)
        self._pedal_modes = ["auto", "always", "off"]
        self._pedal_dd = Gtk.DropDown.new_from_strings(["Auto (When Dry)", "Always Enhance", "Off (Original)"])
        if self._humanize_cfg.auto_pedal_mode in self._pedal_modes:
            self._pedal_dd.set_selected(self._pedal_modes.index(self._humanize_cfg.auto_pedal_mode))
        self._pedal_dd.connect("notify::selected", self._on_auto_pedal_changed)
        pedal_row.append(pedal_lbl)
        pedal_row.append(self._pedal_dd)
        vbox.append(pedal_row)

        vbox.append(Gtk.Separator())

        # Acoustic Space Presets & Mastering EQ
        pre_hdr_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        pre_hdr = Gtk.Label(label="ACOUSTIC SPACE & TONE")
        pre_hdr.add_css_class("gv-section-label")
        pre_hdr.set_hexpand(True)
        pre_hdr.set_halign(Gtk.Align.START)
        reset_btn = Gtk.Button(label="Reset")
        reset_btn.add_css_class("flat")
        reset_btn.connect("clicked", lambda _b: self._apply_preset(self._current_preset))
        pre_hdr_row.append(pre_hdr)
        pre_hdr_row.append(reset_btn)
        vbox.append(pre_hdr_row)

        self._preset_names = list(ACOUSTIC_PRESETS.keys())
        self._preset_dropdown = Gtk.DropDown.new_from_strings(self._preset_names)
        if self._current_preset in self._preset_names:
            self._preset_dropdown.set_selected(self._preset_names.index(self._current_preset))
        self._preset_dropdown.connect("notify::selected", self._on_preset_selected)
        vbox.append(self._preset_dropdown)

        self._add_slider(vbox, "sympathetic", "Sympathetic Resonance", 0.0, 1.0, 0.01, lambda v: f"{int(round(v * 100))}%")
        self._add_slider(vbox, "warmth_db", "Warmth & Analog Wood", -6.0, 6.0, 0.2, lambda v: f"{v:+.1f} dB")
        self._add_slider(vbox, "brilliance_db", "Brilliance (2.8 kHz)", -6.0, 6.0, 0.2, lambda v: f"{v:+.1f} dB")
        self._add_slider(vbox, "air_db", "Air / Sparkle (9.5 kHz)", -6.0, 6.0, 0.2, lambda v: f"{v:+.1f} dB")
        self._add_slider(vbox, "stereo_width", "Stereo Width", 0.4, 1.5, 0.02, lambda v: f"{int(round(v * 100))}%")

        self._vel_dropdown = Gtk.DropDown.new_from_strings(VELOCITY_CURVES)
        self._vel_dropdown.set_selected(self._dsp_cfg.velocity_curve)
        self._vel_dropdown.connect("notify::selected", self._on_vel_curve_selected)
        vbox.append(self._vel_dropdown)

        vbox.append(Gtk.Separator())
        fdn_hdr = Gtk.Label(label="BUILT-IN HALL (WHEN NO VST FX)")
        fdn_hdr.add_css_class("gv-section-label")
        fdn_hdr.set_halign(Gtk.Align.START)
        vbox.append(fdn_hdr)
        self._add_slider(vbox, "reverb_mix", "Hall Mix", 0.0, 0.70, 0.01, lambda v: f"{int(round(v * 100))}%")
        self._add_slider(vbox, "reverb_decay", "Hall Decay", 0.3, 6.0, 0.05, lambda v: f"{v:.2f} s")
        self._add_slider(vbox, "reverb_size", "Room Size", 0.5, 1.5, 0.01, lambda v: f"{int(round(v * 100))}%")
        return scroll

    def _add_hum_slider(
        self,
        parent: Gtk.Box,
        attr: str,
        title: str,
        vmin: float,
        vmax: float,
        step: float,
        fmt_fn: Callable[[float], str],
    ) -> None:
        wrap = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        lbl = Gtk.Label(label=title)
        lbl.add_css_class("gv-slider-label")
        lbl.set_hexpand(True)
        lbl.set_halign(Gtk.Align.START)
        val_lbl = Gtk.Label(label=fmt_fn(getattr(self._humanize_cfg, attr)))
        val_lbl.add_css_class("gv-slider-value")
        hdr.append(lbl)
        hdr.append(val_lbl)

        scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, vmin, vmax, step)
        scale.set_draw_value(False)
        scale.set_value(getattr(self._humanize_cfg, attr))
        scale.connect("value-changed", self._on_hum_slider_changed, attr, val_lbl, fmt_fn)

        wrap.append(hdr)
        wrap.append(scale)
        parent.append(wrap)

    def _add_slider(
        self,
        parent: Gtk.Box,
        attr: str,
        title: str,
        vmin: float,
        vmax: float,
        step: float,
        fmt_fn: Callable[[float], str],
    ) -> None:
        wrap = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        lbl = Gtk.Label(label=title)
        lbl.add_css_class("gv-slider-label")
        lbl.set_hexpand(True)
        lbl.set_halign(Gtk.Align.START)
        val_lbl = Gtk.Label(label=fmt_fn(getattr(self._dsp_cfg, attr)))
        val_lbl.add_css_class("gv-slider-value")
        hdr.append(lbl)
        hdr.append(val_lbl)

        scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, vmin, vmax, step)
        scale.set_draw_value(False)
        scale.set_value(getattr(self._dsp_cfg, attr))
        scale.connect("value-changed", self._on_dsp_slider_changed, attr, val_lbl, fmt_fn)

        wrap.append(hdr)
        wrap.append(scale)
        parent.append(wrap)
        self._slider_updaters[attr] = (scale, val_lbl, fmt_fn)

    def _build_tracks_tab(self) -> Gtk.Widget:
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self._tracks_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self._tracks_box.set_margin_top(10)
        self._tracks_box.set_margin_bottom(14)
        self._tracks_box.set_margin_start(10)
        self._tracks_box.set_margin_end(10)
        scroll.set_child(self._tracks_box)
        return scroll

    def _build_transport_bar(self) -> Gtk.Widget:
        bar = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        bar.add_css_class("gv-transport-bar")

        t_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        self._elapsed_lbl = Gtk.Label(label="00:00")
        self._elapsed_lbl.add_css_class("gv-time-label")
        self._scrubber = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, 100.0, 0.1)
        self._scrubber.set_draw_value(False)
        self._scrubber.set_hexpand(True)
        self._scrubber.connect("change-value", self._on_scrub_change_value)
        self._total_lbl = Gtk.Label(label="00:00")
        self._total_lbl.add_css_class("gv-time-label")

        self._btn_a = Gtk.Button(label="A")
        self._btn_a.set_tooltip_text("Set A-B Loop Start")
        self._btn_a.connect("clicked", self._on_set_a)
        self._btn_b = Gtk.Button(label="B")
        self._btn_b.set_tooltip_text("Set A-B Loop End")
        self._btn_b.connect("clicked", self._on_set_b)
        self._btn_ab_clear = Gtk.Button(icon_name="edit-clear-symbolic")
        self._btn_ab_clear.set_tooltip_text("Clear A-B Loop")
        self._btn_ab_clear.set_sensitive(False)
        self._btn_ab_clear.connect("clicked", lambda _b: self._clear_ab_loop())

        t_row.append(self._elapsed_lbl)
        t_row.append(self._scrubber)
        t_row.append(self._total_lbl)
        t_row.append(self._btn_a)
        t_row.append(self._btn_b)
        t_row.append(self._btn_ab_clear)
        bar.append(t_row)

        c_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)

        left_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        tempo_lbl = Gtk.Label(label="Tempo")
        tempo_lbl.add_css_class("gv-song-meta")
        self._tempo_scale_widget = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.5, 1.5, 0.05)
        self._tempo_scale_widget.set_size_request(105, -1)
        self._tempo_scale_widget.set_draw_value(False)
        self._tempo_scale_widget.set_value(1.0)
        self._tempo_scale_widget.connect("value-changed", self._on_tempo_changed)
        self._tempo_reset_btn = Gtk.Button(label="100%")
        self._tempo_reset_btn.add_css_class("flat")
        self._tempo_reset_btn.set_tooltip_text("Click to reset tempo to 100%")
        self._tempo_reset_btn.connect("clicked", lambda _b: self._tempo_scale_widget.set_value(1.0))

        tr_minus = Gtk.Button(label="−")
        tr_minus.add_css_class("flat")
        tr_minus.connect("clicked", lambda _b: self._set_transpose(self._transpose - 1))
        self._tr_lbl = Gtk.Button(label="0 st")
        self._tr_lbl.add_css_class("flat")
        self._tr_lbl.connect("clicked", lambda _b: self._set_transpose(0))
        tr_plus = Gtk.Button(label="+")
        tr_plus.add_css_class("flat")
        tr_plus.connect("clicked", lambda _b: self._set_transpose(self._transpose + 1))

        left_box.append(tempo_lbl)
        left_box.append(self._tempo_scale_widget)
        left_box.append(self._tempo_reset_btn)
        left_box.append(Gtk.Separator(orientation=Gtk.Orientation.VERTICAL))
        left_box.append(tr_minus)
        left_box.append(self._tr_lbl)
        left_box.append(tr_plus)
        c_row.append(left_box)

        mid_spacer1 = Gtk.Box()
        mid_spacer1.set_hexpand(True)
        c_row.append(mid_spacer1)

        trans_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._shuffle_btn = Gtk.ToggleButton(icon_name="media-playlist-shuffle-symbolic")
        self._shuffle_btn.add_css_class("flat")
        self._shuffle_btn.connect("toggled", lambda b: setattr(self, "_shuffle_enabled", b.get_active()))

        prev_btn = Gtk.Button(icon_name="media-skip-backward-symbolic")
        prev_btn.add_css_class("flat")
        prev_btn.connect("clicked", lambda _b: self._play_prev())

        stop_btn = Gtk.Button(icon_name="media-playback-stop-symbolic")
        stop_btn.add_css_class("flat")
        stop_btn.connect("clicked", lambda _b: self._stop_playback())

        self._play_btn = Gtk.Button(icon_name="media-playback-start-symbolic")
        self._play_btn.add_css_class("gv-play-btn")
        self._play_btn.connect("clicked", lambda _b: self._toggle_play_pause())

        next_btn = Gtk.Button(icon_name="media-skip-forward-symbolic")
        next_btn.add_css_class("flat")
        next_btn.connect("clicked", lambda _b: self._play_next())

        self._loop_btn = Gtk.ToggleButton(icon_name="media-playlist-repeat-symbolic")
        self._loop_btn.add_css_class("flat")
        self._loop_btn.connect("toggled", self._on_loop_toggled)

        trans_box.append(self._shuffle_btn)
        trans_box.append(prev_btn)
        trans_box.append(stop_btn)
        trans_box.append(self._play_btn)
        trans_box.append(next_btn)
        trans_box.append(self._loop_btn)
        c_row.append(trans_box)

        mid_spacer2 = Gtk.Box()
        mid_spacer2.set_hexpand(True)
        c_row.append(mid_spacer2)

        vol_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        vol_icon = Gtk.Image.new_from_icon_name("audio-volume-high-symbolic")
        self._vol_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, 1.25, 0.02)
        self._vol_scale.set_size_request(115, -1)
        self._vol_scale.set_draw_value(False)
        self._vol_scale.set_value(self._dsp_cfg.volume)
        self._vol_scale.connect("value-changed", self._on_volume_changed)
        self._vol_lbl = Gtk.Label(label=f"{int(round(self._dsp_cfg.volume * 100))}%")
        self._vol_lbl.add_css_class("gv-slider-value")
        self._vol_lbl.set_width_chars(4)
        vol_box.append(vol_icon)
        vol_box.append(self._vol_scale)
        vol_box.append(self._vol_lbl)
        c_row.append(vol_box)

        bar.append(c_row)
        return bar

    # ------------------------------------------------------------------ Master FX & Plugins
    def _init_default_master_fx(self) -> None:
        saved_fx = self._settings.get("master_fx", "AUTO")
        if saved_fx is None:
            self._fx_dd.set_selected(0)
            return
        if isinstance(saved_fx, dict):
            p = saved_fx.get("path", "")
            idx = int(saved_fx.get("index", 0))
            for i, ent in enumerate(self._fx_plugins):
                if ent.path == p and ent.plugin_index == idx:
                    self._fx_dd.set_selected(i + 1)
                    return
        # Default: Dragonfly Hall Reverb [CLAP] if discovered
        if self._fx_plugins:
            self._fx_dd.set_selected(1)

    def _on_master_fx_selected(self, dropdown: Gtk.DropDown, _pspec) -> None:
        if self._updating_ui:
            return
        sel = int(dropdown.get_selected())
        if sel == 0:
            self._engine.set_master_fx("", 0)
            self._active_master_fx = None
            self._rebuild_fx_params_ui()
            self._save_settings()
            return
        idx = sel - 1
        if 0 <= idx < len(self._fx_plugins):
            ent = self._fx_plugins[idx]
            if self._engine.set_master_fx(ent.path, ent.plugin_index):
                self._active_master_fx = (ent.path, ent.plugin_index)
                self._tune_dragonfly_defaults(ent)
                self._rebuild_fx_params_ui()
                self._save_settings()
                self._toast(f"Master FX: {ent.display_name}")
            else:
                self._toast(f"Failed to load {ent.display_name}")
                dropdown.set_selected(0)

    def _tune_dragonfly_defaults(self, ent: PluginEntry) -> None:
        if "dragonfly" not in ent.name.lower():
            return
        params = self._engine.get_master_fx_params()
        for p in params:
            low = p.name.lower()
            span = p.max_val - p.min_val
            if span <= 0:
                continue
            # Set warm musical concert hall defaults
            if "dry" in low:
                self._engine.set_master_fx_param(p.id, p.min_val + span * 0.85)
            elif "early" in low and "level" in low:
                self._engine.set_master_fx_param(p.id, p.min_val + span * 0.14)
            elif "late" in low and "level" in low:
                self._engine.set_master_fx_param(p.id, p.min_val + span * 0.24)
            elif "decay" in low:
                self._engine.set_master_fx_param(p.id, min(p.max_val, max(p.min_val, 2.2 if p.max_val > 2.5 else p.min_val + span * 0.35)))

    def _rebuild_fx_params_ui(self) -> None:
        child = self._fx_params_box.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self._fx_params_box.remove(child)
            child = nxt

        if not self._active_master_fx:
            return
        params = self._engine.get_master_fx_params()
        for p in params[:10]:
            wrap = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=1)
            hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
            lbl = Gtk.Label(label=p.name)
            lbl.add_css_class("gv-slider-label")
            lbl.set_hexpand(True)
            lbl.set_halign(Gtk.Align.START)
            lbl.set_ellipsize(Pango.EllipsizeMode.END)
            val_lbl = Gtk.Label(label=f"{p.current_val:.2f}")
            val_lbl.add_css_class("gv-slider-value")
            hdr.append(lbl)
            hdr.append(val_lbl)

            step = max(1e-4, (p.max_val - p.min_val) / 100.0)
            sc = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, p.min_val, p.max_val, step)
            sc.set_draw_value(False)
            sc.set_value(p.current_val)
            sc.connect("value-changed", self._on_fx_param_changed, p.id, val_lbl)
            wrap.append(hdr)
            wrap.append(sc)
            self._fx_params_box.append(wrap)

    def _on_fx_param_changed(self, scale: Gtk.Scale, param_id: int, val_lbl: Gtk.Label) -> None:
        v = scale.get_value()
        val_lbl.set_text(f"{v:.2f}")
        self._engine.set_master_fx_param(param_id, v)

    def _on_global_inst_selected(self, dropdown: Gtk.DropDown, _pspec) -> None:
        if self._updating_ui:
            return
        sel = int(dropdown.get_selected())
        if sel == 0:
            self._engine.set_track_plugin(-1, "", 0)
            self._active_global_inst = None
            self._now_badge_lbl.set_text(self._short_sf_name(self._active_piano_sf))
            return
        idx = sel - 1
        if 0 <= idx < len(self._inst_plugins):
            ent = self._inst_plugins[idx]
            if self._engine.set_track_plugin(-1, ent.path, ent.plugin_index):
                self._active_global_inst = (ent.path, ent.plugin_index)
                self._now_badge_lbl.set_text(ent.name[:18])
                self._toast(f"Global VST/CLAP: {ent.display_name}")
            else:
                self._toast(f"Failed to load {ent.display_name}")
                dropdown.set_selected(0)

    # ------------------------------------------------------------------ Library & Loading
    def _rebuild_recent_entries(self) -> None:
        kept: List[str] = []
        entries: List[LibraryEntry] = []
        seen = set()
        for path in self._recent_files:
            rp = os.path.realpath(path)
            if rp in seen or not os.path.isfile(rp):
                continue
            seen.add(rp)
            kept.append(rp)
            entries.append(LibraryEntry(rp, self._recent_meta.get(rp, "")))
        self._recent_files = kept
        self._recent_entries = entries

    def _sync_active_library(self) -> None:
        self._library = self._recent_entries if self._sidebar_mode == "recent" else self._folder_entries
        if self._current_song_path:
            self._current_song_idx = next(
                (i for i, e in enumerate(self._library) if e.filepath == self._current_song_path),
                -1,
            )
        else:
            self._current_song_idx = -1

    def _on_sidebar_mode_toggled(self, _btn: Gtk.ToggleButton) -> None:
        mode = "recent" if self._tab_recent_btn.get_active() else "folders"
        if mode == self._sidebar_mode:
            return
        self._sidebar_mode = mode
        if mode == "recent":
            self._lib_section_lbl.set_text("RECENT HISTORY")
            self._search_entry.set_placeholder_text("Search history...")
            self._lib_placeholder.set_text(
                "No recent MIDI files yet\nOpen or drop .mid, .mp3, or .pdf"
            )
        else:
            self._lib_section_lbl.set_text("MIDI FOLDERS")
            self._search_entry.set_placeholder_text("Search folders...")
            self._lib_placeholder.set_text(
                "No MIDI folders added yet\nClick + to add a folder"
            )
        self._sync_active_library()
        self._rebuild_library_list()

    def _record_recent_midi(self, filepath: str, duration_str: str = "") -> None:
        rp = os.path.realpath(filepath)
        if not rp.lower().endswith((".mid", ".midi")) or not os.path.isfile(rp):
            return
        self._recent_files = [p for p in self._recent_files if os.path.realpath(p) != rp]
        self._recent_files.insert(0, rp)
        self._recent_files = self._recent_files[:MAX_RECENT_FILES]
        if duration_str:
            self._recent_meta[rp] = duration_str
        self._rebuild_recent_entries()
        self._sync_active_library()
        self._save_settings()

    def _remove_recent_midi(self, filepath: str) -> None:
        rp = os.path.realpath(filepath)
        self._recent_files = [p for p in self._recent_files if os.path.realpath(p) != rp]
        self._recent_meta.pop(rp, None)
        self._rebuild_recent_entries()
        self._sync_active_library()
        self._save_settings()
        self._rebuild_library_list()

    def _on_clear_history_clicked(self, _btn: Optional[Gtk.Button] = None) -> None:
        self._recent_files.clear()
        self._recent_meta.clear()
        self._rebuild_recent_entries()
        self._sync_active_library()
        self._save_settings()
        self._rebuild_library_list()
        self._toast("Cleared recent MIDI history")

    def _rescan_library(self) -> None:
        seen = set()
        items: List[LibraryEntry] = []
        for folder in self._midi_folders:
            if not os.path.isdir(folder):
                continue
            for fn in sorted(os.listdir(folder), key=str.lower):
                if fn.lower().endswith((".mid", ".midi")):
                    full = os.path.realpath(os.path.join(folder, fn))
                    if full not in seen:
                        seen.add(full)
                        items.append(LibraryEntry(full, self._recent_meta.get(full, "")))
        self._folder_entries = items
        self._rebuild_recent_entries()
        self._sync_active_library()
        self._rebuild_library_list()

    def _rebuild_library_list(self) -> None:
        self._clear_history_btn.set_visible(self._sidebar_mode == "recent")
        self._clear_history_btn.set_sensitive(bool(self._recent_entries))

        child = self._lib_listbox.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self._lib_listbox.remove(child)
            child = nxt

        query = self._search_entry.get_text().strip().lower()
        self._filtered_indices.clear()
        for idx, entry in enumerate(self._library):
            if query and query not in entry.title.lower() and query not in entry.filename.lower():
                continue
            self._filtered_indices.append(idx)

            row = Gtk.ListBoxRow()
            row.add_css_class("gv-library-row")
            if self._current_song_path and entry.filepath == self._current_song_path:
                row.add_css_class("active-song")
            row._lib_idx = idx  # type: ignore[attr-defined]

            hbox = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=4)

            rbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            rbox.set_hexpand(True)
            tlbl = Gtk.Label(label=entry.title)
            tlbl.add_css_class("gv-song-title")
            tlbl.set_halign(Gtk.Align.START)
            tlbl.set_ellipsize(Pango.EllipsizeMode.END)
            rbox.append(tlbl)

            if entry.duration_str and entry.parent_dir:
                sub = f"{entry.duration_str} • {entry.parent_dir}"
            elif entry.duration_str:
                sub = entry.duration_str
            elif entry.parent_dir:
                sub = entry.parent_dir
            else:
                sub = "MIDI Sequence"
            mlbl = Gtk.Label(label=sub)
            mlbl.add_css_class("gv-song-meta")
            mlbl.set_halign(Gtk.Align.START)
            mlbl.set_ellipsize(Pango.EllipsizeMode.END)
            rbox.append(mlbl)
            hbox.append(rbox)

            if self._sidebar_mode == "recent":
                rm_btn = Gtk.Button(icon_name="window-close-symbolic")
                rm_btn.add_css_class("flat")
                rm_btn.add_css_class("gv-row-remove-btn")
                rm_btn.set_valign(Gtk.Align.CENTER)
                rm_btn.set_tooltip_text("Remove from history")
                rm_btn.connect("clicked", lambda _b, fp=entry.filepath: self._remove_recent_midi(fp))
                hbox.append(rm_btn)

            row.set_child(hbox)
            self._lib_listbox.append(row)

        self._lib_count_lbl.set_text(str(len(self._filtered_indices)))

    def _on_library_row_activated(self, _lb: Gtk.ListBox, row: Gtk.ListBoxRow) -> None:
        idx = getattr(row, "_lib_idx", -1)
        if 0 <= idx < len(self._library):
            self._load_song_index(idx, autoplay=True)

    def _reload_events_with_humanizer(self, preserve_pos: bool = False) -> None:
        if not self._current_midi:
            return
        st = self._engine.poll_state()
        was_playing = bool(st.is_playing)
        old_pos = st.current_time
        events = humanize_midi_events(self._current_midi, self._humanize_cfg, self._force_piano)
        dur = max(self._current_midi.duration_sec, max((e.time_sec for e in events), default=0.0))
        self._engine.load_events(events, dur)
        if preserve_pos:
            self._engine.seek(min(dur, old_pos))
            if was_playing:
                self._engine.play()

    def _load_song_path(self, filepath: str, autoplay: bool = True) -> bool:
        rp = os.path.realpath(filepath)
        try:
            parsed = parse_midi(rp)
        except Exception as exc:
            self._toast(f"Failed to parse MIDI: {exc}")
            return False

        dur_str = f"{fmt_time(parsed.duration_sec)} • {int(round(parsed.initial_bpm))} BPM • {len(parsed.tracks)} trk"
        self._current_song_path = rp
        self._current_midi = parsed
        self._record_recent_midi(rp, dur_str)
        for fe in self._folder_entries:
            if fe.filepath == rp:
                fe.duration_str = dur_str

        self._clear_ab_loop(silent=True)
        self._muted_tracks.clear()
        self._solo_tracks.clear()
        self._track_gains.clear()
        self._track_programs.clear()
        self._selected_track = None
        for t_idx in list(self._track_plugins.keys()):
            self._engine.set_track_plugin(t_idx, "", 0)
        self._track_plugins.clear()

        self._engine.clear_track_states()
        self._reload_events_with_humanizer(preserve_pos=False)
        self._visualizer.set_midi_data(parsed.notes, parsed.bar_times, parsed.tracks)
        self._multitrack.set_midi_data(parsed)
        self._sync_track_visuals()
        self._rebuild_tracks_panel(parsed)

        if len(parsed.tracks) >= 3:
            if self._view_mode == "waterfall":
                self._set_view_mode("split")
        elif self._view_mode != "multitrack":
            self._set_view_mode("waterfall")

        self._now_title_lbl.set_text(parsed.title)
        self._bpm_pill.set_text(f"{parsed.initial_bpm:.0f} BPM")
        self._ts_pill.set_text(f"{parsed.time_sig[0]}/{parsed.time_sig[1]}")
        self._total_lbl.set_text(fmt_time(parsed.duration_sec))
        self._elapsed_lbl.set_text("00:00")

        self._updating_ui = True
        self._scrubber.set_range(0.0, max(1.0, parsed.duration_sec))
        self._scrubber.set_value(0.0)
        self._updating_ui = False

        self._rebuild_library_list()
        if autoplay:
            self._engine.play()
        return True

    def _load_song_index(self, idx: int, autoplay: bool = True) -> None:
        if not (0 <= idx < len(self._library)):
            return
        self._load_song_path(self._library[idx].filepath, autoplay=autoplay)

    def _on_view_mode_btn(self, btn: Gtk.ToggleButton, mode: str) -> None:
        if self._updating_ui or not btn.get_active():
            return
        self._set_view_mode(mode)

    def _set_view_mode(self, mode: str) -> None:
        if mode not in ("split", "multitrack", "waterfall"):
            mode = "split"
        self._view_mode = mode
        if hasattr(self, "_multitrack"):
            self._multitrack.set_visible(mode in ("split", "multitrack"))
        if hasattr(self, "_visualizer"):
            self._visualizer.set_visible(mode in ("split", "waterfall"))
        if hasattr(self, "_view_split_btn"):
            prev = self._updating_ui
            self._updating_ui = True
            try:
                self._view_split_btn.set_active(mode == "split")
                self._view_mt_btn.set_active(mode == "multitrack")
                self._view_wf_btn.set_active(mode == "waterfall")
            finally:
                self._updating_ui = prev

    def _on_timeline_seek(self, sec: float) -> None:
        if not self._current_midi:
            return
        clamped = max(0.0, min(self._current_midi.duration_sec, float(sec)))
        self._engine.seek(clamped)
        self._elapsed_lbl.set_text(fmt_time(clamped))

    def _sync_track_visuals(self) -> None:
        self._visualizer.set_track_states(self._muted_tracks, self._solo_tracks)
        self._multitrack.set_track_states(
            self._muted_tracks, self._solo_tracks, self._track_gains, self._track_programs
        )
        self._multitrack.set_selected_track(self._selected_track)

    def _rebuild_tracks_panel(self, parsed: ParsedMidi) -> None:
        self._track_card_widgets.clear()
        child = self._tracks_box.get_first_child()
        while child is not None:
            nxt = child.get_next_sibling()
            self._tracks_box.remove(child)
            child = nxt

        if not parsed.tracks:
            lbl = Gtk.Label(label="No note tracks found.")
            lbl.add_css_class("gv-song-meta")
            self._tracks_box.append(lbl)
            return

        # Top Auto-Balance, Save Mix & FL-Studio export actions
        act_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        auto_bal_btn = Gtk.Button(label="Auto-Balance")
        auto_bal_btn.set_hexpand(True)
        auto_bal_btn.add_css_class("suggested-action")
        auto_bal_btn.set_tooltip_text("Automatically bring quiet leads/guitars forward and tame loud pads/bass")
        auto_bal_btn.connect("clicked", lambda _b: self._on_auto_balance_mix())

        save_mix_btn = Gtk.Button(label="Save Mix .mid")
        save_mix_btn.set_tooltip_text("Export customized Mute/Solo/Volume/Instrument mix as a .mid file")
        save_mix_btn.connect("clicked", lambda _b: self._on_export_full_mix_midi())

        exp_all_btn = Gtk.Button(label="Stems (FL)")
        exp_all_btn.set_tooltip_text("Export each musical instrument into its own .mid file for FL Studio")
        exp_all_btn.connect("clicked", lambda _b: self._on_export_all_tracks_midi())

        reset_mix_btn = Gtk.Button(label="Reset")
        reset_mix_btn.set_tooltip_text("Reset Mute/Solo and all instrument volumes to 100%")
        reset_mix_btn.connect("clicked", lambda _b: self._reset_track_mix())

        act_row.append(auto_bal_btn)
        act_row.append(save_mix_btn)
        act_row.append(exp_all_btn)
        act_row.append(reset_mix_btn)
        self._tracks_box.append(act_row)

        # Collapsible Group Role Volume controls (0%..200%)
        role_exp = Gtk.Expander(label="Group Volume by Instrument Role")
        role_exp.set_expanded(False)
        role_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        role_card.add_css_class("gv-track-card")
        role_card.set_margin_top(4)
        self._role_scales: List[Tuple[Tuple[str, ...], Gtk.Scale, Gtk.Label]] = []
        role_specs = [
            ("Lead & Guitars", ("guitar", "lead")),
            ("Piano & Keys", ("piano",)),
            ("Bass", ("bass",)),
            ("Strings & Pads", ("strings_pad",)),
            ("Drums", ("drums",)),
        ]
        for r_label, r_keys in role_specs:
            rr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            rl = Gtk.Label(label=r_label)
            rl.add_css_class("gv-song-meta")
            rl.set_width_chars(14)
            rl.set_halign(Gtk.Align.START)
            r_sc = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, 2.0, 0.05)
            r_sc.set_draw_value(False)
            r_sc.set_hexpand(True)
            r_sc.set_value(1.0)
            r_vl = Gtk.Label(label="100%")
            r_vl.add_css_class("gv-slider-value")
            r_vl.set_width_chars(4)
            r_sc.connect("value-changed", self._on_role_group_gain_changed, r_keys, r_vl)
            rr.append(rl)
            rr.append(r_sc)
            rr.append(r_vl)
            role_card.append(rr)
            self._role_scales.append((r_keys, r_sc, r_vl))
        role_exp.set_child(role_card)
        self._tracks_box.append(role_exp)

        plugin_labels = ["Auto SoundFont"] + [p.display_name for p in self._inst_plugins]
        gm_labels = [f"{i:03d} {name}" for i, name in enumerate(GM_INSTRUMENTS)]

        for trk in parsed.tracks:
            outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
            outer.add_css_class("gv-track-card")
            if self._selected_track == trk.index:
                outer.add_css_class("gv-track-focused")

            card = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            swatch = Gtk.DrawingArea()
            swatch.set_content_width(10)
            swatch.set_content_height(32)
            col = trk.color_hex
            swatch.set_draw_func(lambda _a, cr, w, h, c=col: self._draw_swatch(cr, w, h, c))
            card.append(swatch)

            info = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
            info.set_hexpand(True)
            tname = Gtk.Label(label=trk.name)
            tname.add_css_class("gv-song-title")
            tname.set_halign(Gtk.Align.START)
            tname.set_ellipsize(Pango.EllipsizeMode.END)

            eff_prog = self._track_programs.get(trk.index, trk.program)
            if self._force_piano and trk.channel != 9:
                inst_txt = "Grand Piano"
            elif trk.channel != 9 and 0 <= eff_prog < len(GM_INSTRUMENTS):
                inst_txt = GM_INSTRUMENTS[eff_prog]
            else:
                inst_txt = trk.instrument_name
            sub = Gtk.Label(label=f"{inst_txt} • {trk.note_count} notes")
            sub.add_css_class("gv-song-meta")
            sub.set_halign(Gtk.Align.START)
            sub.set_ellipsize(Pango.EllipsizeMode.END)
            info.append(tname)
            info.append(sub)
            card.append(info)

            mute_btn = Gtk.ToggleButton(label="M", active=(trk.index in self._muted_tracks))
            mute_btn.add_css_class("gv-mute-btn")
            mute_btn.connect("toggled", self._on_track_mute, trk.index)

            solo_btn = Gtk.ToggleButton(label="S", active=(trk.index in self._solo_tracks))
            solo_btn.add_css_class("gv-solo-btn")
            solo_btn.connect("toggled", self._on_track_solo, trk.index)

            exp_trk_btn = Gtk.Button(icon_name="document-save-symbolic")
            exp_trk_btn.add_css_class("flat")
            exp_trk_btn.add_css_class("gv-track-export-btn")
            exp_trk_btn.set_tooltip_text(f"Export {trk.name} as a separate .mid file")
            exp_trk_btn.connect("clicked", lambda _b, ti=trk.index: self._on_export_single_track_midi(ti))

            card.append(mute_btn)
            card.append(solo_btn)
            card.append(exp_trk_btn)
            outer.append(card)

            # Volume fader row (0%..200%)
            vol_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            vol_row.add_css_class("gv-track-vol-row")
            vol_lbl_cap = Gtk.Label(label="Vol")
            vol_lbl_cap.add_css_class("gv-song-meta")
            cur_gain = self._track_gains.get(trk.index, 1.0)
            gain_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, 2.0, 0.05)
            gain_scale.set_draw_value(False)
            gain_scale.set_hexpand(True)
            gain_scale.set_value(cur_gain)
            gain_lbl = Gtk.Label(label=f"{int(round(cur_gain * 100))}%")
            gain_lbl.add_css_class("gv-slider-value")
            gain_lbl.set_width_chars(4)
            gain_scale.connect("value-changed", self._on_track_gain_slider, trk.index)
            vol_row.append(vol_lbl_cap)
            vol_row.append(gain_scale)
            vol_row.append(gain_lbl)
            outer.append(vol_row)

            # GM Instrument swapper for non-drum tracks
            if trk.channel != 9:
                prog_dd = Gtk.DropDown.new_from_strings(gm_labels)
                prog_dd.set_selected(max(0, min(127, eff_prog)))
                prog_dd.set_tooltip_text("Swap SoundFont GM instrument for this track")
                prog_dd.connect("notify::selected", self._on_track_program_selected, trk.index)
                outer.append(prog_dd)

            if self._inst_plugins:
                plug_dd = Gtk.DropDown.new_from_strings(plugin_labels)
                plug_dd.connect("notify::selected", self._on_track_plugin_selected, trk.index)
                outer.append(plug_dd)

            self._track_card_widgets[trk.index] = {
                "card": outer,
                "sub": sub,
                "note_count": trk.note_count,
                "mute_btn": mute_btn,
                "solo_btn": solo_btn,
                "gain_scale": gain_scale,
                "gain_lbl": gain_lbl,
            }
            self._tracks_box.append(outer)

    def _on_track_plugin_selected(self, dd: Gtk.DropDown, _pspec, trk_idx: int) -> None:
        sel = int(dd.get_selected())
        if sel == 0:
            self._engine.set_track_plugin(trk_idx, "", 0)
            self._track_plugins.pop(trk_idx, None)
            return
        idx = sel - 1
        if 0 <= idx < len(self._inst_plugins):
            ent = self._inst_plugins[idx]
            if self._engine.set_track_plugin(trk_idx, ent.path, ent.plugin_index):
                self._track_plugins[trk_idx] = (ent.path, ent.plugin_index)
                self._toast(f"Track {trk_idx + 1} → {ent.display_name}")
            else:
                self._toast(f"Failed to load {ent.display_name}")
                dd.set_selected(0)

    @staticmethod
    def _draw_swatch(cr, w: int, h: int, hex_color: str) -> None:
        hc = hex_color.lstrip("#")
        r = int(hc[0:2], 16) / 255.0
        g = int(hc[2:4], 16) / 255.0
        b = int(hc[4:6], 16) / 255.0
        cr.set_source_rgb(r, g, b)
        cr.rectangle(0, 0, w, h)
        cr.fill()

    def _on_track_mute(self, btn: Gtk.ToggleButton, trk_idx: int) -> None:
        if self._updating_ui:
            return
        self._set_track_mute(trk_idx, btn.get_active())

    def _toggle_track_mute(self, trk_idx: int) -> None:
        self._set_track_mute(trk_idx, trk_idx not in self._muted_tracks)

    def _set_track_mute(self, trk_idx: int, m: bool) -> None:
        if m:
            self._muted_tracks.add(trk_idx)
        else:
            self._muted_tracks.discard(trk_idx)
        self._engine.set_track_mute(trk_idx, m)
        w = self._track_card_widgets.get(trk_idx)
        if w and w["mute_btn"].get_active() != m:
            prev = self._updating_ui
            self._updating_ui = True
            try:
                w["mute_btn"].set_active(m)
            finally:
                self._updating_ui = prev
        self._sync_track_visuals()

    def _on_track_solo(self, btn: Gtk.ToggleButton, trk_idx: int) -> None:
        if self._updating_ui:
            return
        self._set_track_solo(trk_idx, btn.get_active())

    def _toggle_track_solo(self, trk_idx: int) -> None:
        self._set_track_solo(trk_idx, trk_idx not in self._solo_tracks)

    def _set_track_solo(self, trk_idx: int, s: bool) -> None:
        if s:
            self._solo_tracks.add(trk_idx)
        else:
            self._solo_tracks.discard(trk_idx)
        self._engine.set_track_solo(trk_idx, s)
        w = self._track_card_widgets.get(trk_idx)
        if w and w["solo_btn"].get_active() != s:
            prev = self._updating_ui
            self._updating_ui = True
            try:
                w["solo_btn"].set_active(s)
            finally:
                self._updating_ui = prev
        self._sync_track_visuals()

    def _on_track_gain_slider(self, scale: Gtk.Scale, trk_idx: int) -> None:
        if self._updating_ui:
            return
        self._set_track_gain(trk_idx, float(scale.get_value()))

    def _set_track_gain(self, trk_idx: int, gain: float) -> None:
        g = max(0.0, min(2.0, float(gain)))
        self._track_gains[trk_idx] = g
        self._engine.set_track_gain(trk_idx, g)
        w = self._track_card_widgets.get(trk_idx)
        if w:
            prev = self._updating_ui
            self._updating_ui = True
            try:
                if abs(float(w["gain_scale"].get_value()) - g) > 1e-3:
                    w["gain_scale"].set_value(g)
                w["gain_lbl"].set_text(f"{int(round(g * 100))}%")
            finally:
                self._updating_ui = prev
        self._sync_track_visuals()

    def _on_role_group_gain_changed(
        self,
        scale: Gtk.Scale,
        role_keys: Tuple[str, ...],
        val_lbl: Gtk.Label,
    ) -> None:
        if self._updating_ui or not self._current_midi:
            return
        g = max(0.0, min(2.0, float(scale.get_value())))
        val_lbl.set_text(f"{int(round(g * 100))}%")
        for trk in self._current_midi.tracks:
            eff_prog = self._track_programs.get(trk.index, trk.program)
            role = classify_instrument_role(eff_prog, trk.channel == 9, trk.name)
            if role in role_keys:
                self._set_track_gain(trk.index, g)

    def _on_auto_balance_mix(self) -> None:
        if not self._current_midi or not self._current_midi.tracks:
            self._toast("Load a multi-track MIDI first before auto-balancing")
            return
        gains = compute_auto_balance_gains(self._current_midi)
        if not gains:
            return
        for trk_idx, g in gains.items():
            self._set_track_gain(trk_idx, g)
        prev = self._updating_ui
        self._updating_ui = True
        try:
            for _rk, sc, vl in getattr(self, "_role_scales", ()):
                sc.set_value(1.0)
                vl.set_text("100%")
        finally:
            self._updating_ui = prev
        self._toast(f"Auto-balanced {len(gains)} tracks (leads forward, pads/bass tamed)")

    def _on_track_program_selected(self, dd: Gtk.DropDown, _pspec, trk_idx: int) -> None:
        if self._updating_ui:
            return
        prog = int(dd.get_selected())
        self._set_track_program(trk_idx, prog)

    def _set_track_program(self, trk_idx: int, prog: int) -> None:
        prog = max(0, min(127, int(prog)))
        self._track_programs[trk_idx] = prog
        self._engine.set_track_program(trk_idx, prog)
        w = self._track_card_widgets.get(trk_idx)
        if w:
            inst_txt = "Grand Piano" if self._force_piano else GM_INSTRUMENTS[prog]
            w["sub"].set_text(f"{inst_txt} • {w['note_count']} notes")
        self._sync_track_visuals()

    def _select_track(self, trk_idx: int) -> None:
        self._selected_track = None if self._selected_track == trk_idx else trk_idx
        for idx, w in self._track_card_widgets.items():
            if idx == self._selected_track:
                w["card"].add_css_class("gv-track-focused")
            else:
                w["card"].remove_css_class("gv-track-focused")
        self._multitrack.set_selected_track(self._selected_track)

    def _reset_track_mix(self) -> None:
        for idx in list(self._muted_tracks):
            self._engine.set_track_mute(idx, False)
        for idx in list(self._solo_tracks):
            self._engine.set_track_solo(idx, False)
        for idx in list(self._track_gains.keys()):
            self._engine.set_track_gain(idx, 1.0)
        self._muted_tracks.clear()
        self._solo_tracks.clear()
        self._track_gains.clear()
        prev = self._updating_ui
        self._updating_ui = True
        try:
            for w in self._track_card_widgets.values():
                w["mute_btn"].set_active(False)
                w["solo_btn"].set_active(False)
                w["gain_scale"].set_value(1.0)
                w["gain_lbl"].set_text("100%")
            for _rk, sc, vl in getattr(self, "_role_scales", ()):
                sc.set_value(1.0)
                vl.set_text("100%")
        finally:
            self._updating_ui = prev
        self._sync_track_visuals()
        self._toast("Track mixer reset to 100%")

    def _on_export_single_track_midi(self, trk_idx: int) -> None:
        if not self._current_midi:
            return
        trk = next((t for t in self._current_midi.tracks if t.index == trk_idx), None)
        if not trk:
            return
        dlg = Gtk.FileDialog(title=f"Export Separated Track: {trk.name}")
        base = os.path.splitext(os.path.basename(self._current_midi.filepath))[0]
        safe_trk = trk.name.replace("/", "_").replace(" ", "_")
        dlg.set_initial_name(f"{base}_{safe_trk}.mid")

        def on_done(d: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
            try:
                gf = d.save_finish(res)
                if not gf or not gf.get_path():
                    return
                out_p = gf.get_path()
                if not out_p.lower().endswith(".mid"):
                    out_p += ".mid"
                n_cnt = export_single_track_midi(
                    self._current_midi,
                    trk_idx,
                    out_p,
                    gain=self._track_gains.get(trk_idx, 1.0),
                    program_override=self._track_programs.get(trk_idx),
                )
                self._toast(f"Exported {trk.name} ({n_cnt} notes) → {os.path.basename(out_p)}")
            except GLib.Error:
                pass
            except Exception as exc:
                self._toast(f"Export failed: {exc}")

        dlg.save(self, None, on_done)

    def _on_export_all_tracks_midi(self) -> None:
        if not self._current_midi or not self._current_midi.tracks:
            self._toast("Load a multi-track MIDI first before exporting stems")
            return
        dlg = Gtk.FileDialog(title="Select Folder to Export All Separated Tracks (FL Studio Ready)")

        def on_done(d: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
            try:
                gf = d.select_folder_finish(res)
                if not gf or not gf.get_path():
                    return
                base = os.path.splitext(os.path.basename(self._current_midi.filepath))[0]
                stem_dir = os.path.join(os.path.realpath(gf.get_path()), f"{base}_Stems")
                files = export_all_tracks_midi(
                    self._current_midi,
                    stem_dir,
                    track_gains=self._track_gains,
                    track_programs=self._track_programs,
                )
                toast = Adw.Toast.new(f"Exported {len(files)} instrument MIDIs to {os.path.basename(stem_dir)}/")
                toast.set_timeout(7)
                toast.set_button_label("Open Folder")
                toast.connect("button-clicked", lambda _t, p=stem_dir: subprocess.Popen(["xdg-open", p]))
                self._toast_overlay.add_toast(toast)
            except GLib.Error:
                pass
            except Exception as exc:
                self._toast(f"Stem export failed: {exc}")

        dlg.select_folder(self, None, on_done)

    def _on_export_full_mix_midi(self) -> None:
        if not self._current_midi or not self._current_midi.tracks:
            self._toast("Load a MIDI first before saving customized mix")
            return
        dlg = Gtk.FileDialog(title="Save Customized Mix as MIDI")
        base = os.path.splitext(os.path.basename(self._current_midi.filepath))[0]
        dlg.set_initial_name(f"{base}_Mix.mid")

        def on_done(d: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
            try:
                gf = d.save_finish(res)
                if not gf or not gf.get_path():
                    return
                out_p = gf.get_path()
                if not out_p.lower().endswith(".mid"):
                    out_p += ".mid"
                cnt = export_full_mix_midi(
                    self._current_midi,
                    out_p,
                    muted_tracks=self._muted_tracks,
                    solo_tracks=self._solo_tracks,
                    track_gains=self._track_gains,
                    track_programs=self._track_programs,
                )
                self._toast(f"Saved customized mix ({cnt} notes) → {os.path.basename(out_p)}")
            except GLib.Error:
                pass
            except Exception as exc:
                self._toast(f"Save mix failed: {exc}")

        dlg.save(self, None, on_done)

    # ------------------------------------------------------------------ Humanizer & Acoustics
    def _on_humanize_toggled(self, sw: Gtk.Switch, _pspec) -> None:
        self._humanize_cfg.enabled = sw.get_active()
        self._human_pill.set_visible(self._humanize_cfg.enabled)
        self._reload_events_with_humanizer(preserve_pos=True)
        self._save_settings()

    def _on_hum_slider_changed(
        self,
        scale: Gtk.Scale,
        attr: str,
        val_lbl: Gtk.Label,
        fmt_fn: Callable[[float], str],
    ) -> None:
        v = scale.get_value()
        val_lbl.set_text(fmt_fn(v))
        setattr(self._humanize_cfg, attr, v)
        if self._humanize_cfg.enabled:
            self._reload_events_with_humanizer(preserve_pos=True)
        self._save_settings()

    def _on_auto_pedal_changed(self, dd: Gtk.DropDown, _pspec) -> None:
        sel = int(dd.get_selected())
        if 0 <= sel < len(self._pedal_modes):
            self._humanize_cfg.auto_pedal_mode = self._pedal_modes[sel]
            if self._humanize_cfg.enabled:
                self._reload_events_with_humanizer(preserve_pos=True)
            self._save_settings()

    @staticmethod
    def _short_sf_name(path: str) -> str:
        low = os.path.basename(path).lower()
        if "balwin" in low or "baldwin" in low:
            return "Baldwin Monarch"
        if "salamander" in low:
            return "Salamander C5"
        if "musescore_general_hq" in low:
            return "MuseScore HQ"
        if "ydp" in low:
            return "YDP Grand"
        if "generaluser" in low:
            return "GeneralUser GS"
        return os.path.splitext(os.path.basename(path))[0][:18] or "Default"

    def _on_piano_sf_selected(self, dropdown: Gtk.DropDown, _pspec) -> None:
        if self._updating_ui:
            return
        idx = int(dropdown.get_selected())
        if 0 <= idx < len(self._piano_sf_paths):
            path = self._piano_sf_paths[idx]
            if path != self._active_piano_sf:
                self._switch_piano_soundfont(path)

    def _on_gm_sf_selected(self, dropdown: Gtk.DropDown, _pspec) -> None:
        if self._updating_ui:
            return
        idx = int(dropdown.get_selected())
        if 0 <= idx < len(self._gm_sf_paths):
            path = self._gm_sf_paths[idx]
            if path != self._active_gm_sf and self._engine.set_gm_soundfont(path):
                self._active_gm_sf = path
                self._save_settings()
                self._toast(f"GM Bank: {os.path.basename(path)}")

    def _switch_piano_soundfont(self, path: str) -> None:
        if not os.path.isfile(path):
            self._toast("SoundFont file not found")
            return
        if self._engine.set_piano_soundfont(path):
            self._active_piano_sf = path
            if not self._active_global_inst:
                self._now_badge_lbl.set_text(self._short_sf_name(path))
            self._save_settings()
            self._toast(f"Piano SoundFont: {os.path.basename(path)}")
        else:
            self._toast("Failed to load SoundFont")

    def _on_rig_preset_selected(self, dropdown: Gtk.DropDown, _pspec) -> None:
        if self._updating_ui:
            return
        idx = int(dropdown.get_selected())
        if idx > 0:
            self._apply_studio_rig_preset(idx)

    @staticmethod
    def _find_best_sf_idx(paths: List[str], keywords: Tuple[str, ...]) -> Optional[int]:
        for kw in keywords:
            for i, p in enumerate(paths):
                if kw in os.path.basename(p).lower():
                    return i
        return 0 if paths else None

    @staticmethod
    def _find_best_plugin_idx(plugins: List[PluginEntry], keywords: Tuple[str, ...]) -> Optional[int]:
        for kw in keywords:
            for i, ent in enumerate(plugins):
                hay = f"{ent.name} {ent.display_name}".lower()
                if kw in hay:
                    return i
        return None

    def _apply_studio_rig_preset(self, preset_idx: int) -> None:
        specs = {
            1: dict(
                piano_kws=("salamander", "balwin", "baldwin", "ydp", "musescore"),
                gm_kws=("musescore_general_hq", "generaluser", "musescore"),
                force_piano=True,
                inst_kws=None,
                fx_kws=("dragonfly hall", "hall"),
                acoustic="Concert Hall (Carnegie)",
                humanize=True,
            ),
            2: dict(
                piano_kws=("balwin", "baldwin", "ydp", "salamander"),
                gm_kws=("generaluser", "musescore_general_hq", "musescore"),
                force_piano=True,
                inst_kws=None,
                fx_kws=("dragonfly room", "early reflections", "room"),
                acoustic="Recital Room",
                humanize=True,
            ),
            3: dict(
                piano_kws=("salamander", "balwin", "baldwin", "ydp"),
                gm_kws=("musescore_general_hq", "sonatina", "generaluser", "fluidr3", "musescore"),
                force_piano=False,
                inst_kws=None,
                fx_kws=("dragonfly hall", "hall"),
                acoustic="Concert Hall (Carnegie)",
                humanize=False,
            ),
            4: dict(
                piano_kws=("balwin", "baldwin", "ydp", "salamander"),
                gm_kws=("generaluser", "fluidr3", "musescore_general_hq", "musescore"),
                force_piano=False,
                inst_kws=None,
                fx_kws=("dragonfly plate", "dragonfly room", "plate"),
                acoustic="Intimate Studio",
                humanize=False,
            ),
            5: dict(
                piano_kws=("ydp", "balwin", "baldwin"),
                gm_kws=("generaluser", "musescore"),
                force_piano=False,
                inst_kws=("surge xt [clap]", "surge xt"),
                fx_kws=("dragonfly hall", "hall"),
                acoustic="Concert Hall (Carnegie)",
                humanize=False,
            ),
            6: dict(
                piano_kws=("ydp", "musescore_general.sf3", "generaluser"),
                gm_kws=("musescore_general.sf3", "generaluser", "musescore"),
                force_piano=False,
                inst_kws=None,
                fx_kws=(),
                acoustic="Recital Room",
                humanize=False,
            ),
        }
        cfg = specs.get(preset_idx)
        if not cfg:
            return

        p_idx = self._find_best_sf_idx(self._piano_sf_paths, cfg["piano_kws"])
        g_idx = self._find_best_sf_idx(self._gm_sf_paths, cfg["gm_kws"])
        inst_idx = self._find_best_plugin_idx(self._inst_plugins, cfg["inst_kws"]) if cfg["inst_kws"] else None
        fx_idx = self._find_best_plugin_idx(self._fx_plugins, cfg["fx_kws"]) if cfg["fx_kws"] else None

        self._updating_ui = True
        try:
            self._rig_dd.set_selected(preset_idx)
            if p_idx is not None:
                p_path = self._piano_sf_paths[p_idx]
                if self._engine.set_piano_soundfont(p_path):
                    self._active_piano_sf = p_path
                    self._piano_sf_dd.set_selected(p_idx)
            if g_idx is not None:
                g_path = self._gm_sf_paths[g_idx]
                if self._engine.set_gm_soundfont(g_path):
                    self._active_gm_sf = g_path
                    self._gm_sf_dd.set_selected(g_idx)

            self._force_piano = bool(cfg["force_piano"])
            self._force_switch.set_active(self._force_piano)
            self._engine.set_force_piano(self._force_piano)

            if inst_idx is not None:
                ent_i = self._inst_plugins[inst_idx]
                if self._engine.set_track_plugin(-1, ent_i.path, ent_i.plugin_index):
                    self._active_global_inst = (ent_i.path, ent_i.plugin_index)
                    self._inst_dd.set_selected(inst_idx + 1)
                    self._now_badge_lbl.set_text(ent_i.name[:18])
            else:
                self._engine.set_track_plugin(-1, "", 0)
                self._active_global_inst = None
                self._inst_dd.set_selected(0)
                self._now_badge_lbl.set_text(self._short_sf_name(self._active_piano_sf))

            if fx_idx is not None:
                ent_fx = self._fx_plugins[fx_idx]
                if self._engine.set_master_fx(ent_fx.path, ent_fx.plugin_index):
                    self._active_master_fx = (ent_fx.path, ent_fx.plugin_index)
                    self._tune_dragonfly_defaults(ent_fx)
                    self._fx_dd.set_selected(fx_idx + 1)
                    self._rebuild_fx_params_ui()
            else:
                self._engine.set_master_fx("", 0)
                self._active_master_fx = None
                self._fx_dd.set_selected(0)
                self._rebuild_fx_params_ui()

            ac_name = cfg["acoustic"]
            if ac_name in self._preset_names:
                self._current_preset = ac_name
                keep_vol = self._dsp_cfg.volume
                self._dsp_cfg = DspConfig(**vars(ACOUSTIC_PRESETS[ac_name]))
                self._dsp_cfg.volume = keep_vol
                self._engine.set_dsp_config(self._dsp_cfg)
                self._preset_dropdown.set_selected(self._preset_names.index(ac_name))

            self._humanize_cfg.enabled = bool(cfg["humanize"])
            self._hum_switch.set_active(self._humanize_cfg.enabled)
            self._human_pill.set_visible(self._humanize_cfg.enabled)
        finally:
            self._updating_ui = False

        self._apply_dsp_to_sliders()
        if self._current_midi:
            self._reload_events_with_humanizer(preserve_pos=True)
            self._rebuild_tracks_panel(self._current_midi)
        self._save_settings()
        self._toast(f"Studio Rig applied: {self._rig_preset_names[preset_idx]}", timeout=4)

    def _on_force_piano_toggled(self, sw: Gtk.Switch, _pspec) -> None:
        if self._updating_ui:
            return
        self._force_piano = sw.get_active()
        self._engine.set_force_piano(self._force_piano)
        if self._current_midi:
            self._reload_events_with_humanizer(preserve_pos=True)
            self._rebuild_tracks_panel(self._current_midi)
        self._save_settings()

    def _on_preset_selected(self, dropdown: Gtk.DropDown, _pspec) -> None:
        if self._updating_ui:
            return
        idx = int(dropdown.get_selected())
        if 0 <= idx < len(self._preset_names):
            self._apply_preset(self._preset_names[idx])

    def _apply_preset(self, name: str) -> None:
        if name not in ACOUSTIC_PRESETS:
            return
        self._current_preset = name
        keep_vol = self._dsp_cfg.volume
        self._dsp_cfg = DspConfig(**vars(ACOUSTIC_PRESETS[name]))
        self._dsp_cfg.volume = keep_vol
        self._engine.set_dsp_config(self._dsp_cfg)
        self._apply_dsp_to_sliders()
        self._save_settings()
        self._toast(f"Preset: {name}")

    def _apply_dsp_to_sliders(self) -> None:
        self._updating_ui = True
        try:
            for attr, (scale, val_lbl, fmt_fn) in self._slider_updaters.items():
                v = getattr(self._dsp_cfg, attr)
                scale.set_value(v)
                val_lbl.set_text(fmt_fn(v))
            self._vel_dropdown.set_selected(self._dsp_cfg.velocity_curve)
            self._vol_scale.set_value(self._dsp_cfg.volume)
            self._vol_lbl.set_text(f"{int(round(self._dsp_cfg.volume * 100))}%")
        finally:
            self._updating_ui = False

    def _on_dsp_slider_changed(
        self,
        scale: Gtk.Scale,
        attr: str,
        val_lbl: Gtk.Label,
        fmt_fn: Callable[[float], str],
    ) -> None:
        v = scale.get_value()
        val_lbl.set_text(fmt_fn(v))
        if self._updating_ui:
            return
        setattr(self._dsp_cfg, attr, v)
        self._engine.set_dsp_config(self._dsp_cfg)
        self._save_settings()

    def _on_vel_curve_selected(self, dropdown: Gtk.DropDown, _pspec) -> None:
        if self._updating_ui:
            return
        self._dsp_cfg.velocity_curve = int(dropdown.get_selected())
        self._engine.set_dsp_config(self._dsp_cfg)
        self._save_settings()

    # ------------------------------------------------------------------ Transport
    def _toggle_play_pause(self) -> None:
        st = self._engine.poll_state()
        if st.is_playing:
            self._engine.pause()
        else:
            if not self._current_midi and self._library:
                self._load_song_index(0, autoplay=True)
            else:
                self._engine.play()

    def _stop_playback(self) -> None:
        self._engine.stop()

    def _play_next(self) -> None:
        if not self._library:
            return
        if self._shuffle_enabled and len(self._library) > 1:
            choices = [i for i in range(len(self._library)) if i != self._current_song_idx]
            nxt = random.choice(choices)
        else:
            nxt = (self._current_song_idx + 1) % len(self._library)
        self._load_song_index(nxt, autoplay=True)

    def _play_prev(self) -> None:
        if not self._library:
            return
        st = self._engine.poll_state()
        if st.current_time > 3.0:
            self._engine.seek(0.0)
            return
        prv = (self._current_song_idx - 1) % len(self._library)
        self._load_song_index(prv, autoplay=True)

    def _on_scrub_change_value(self, _scale: Gtk.Scale, _scroll: Gtk.ScrollType, value: float) -> bool:
        if self._updating_ui or not self._current_midi:
            return False
        clamped = max(0.0, min(self._current_midi.duration_sec, value))
        self._engine.seek(clamped)
        self._elapsed_lbl.set_text(fmt_time(clamped))
        return False

    def _on_loop_toggled(self, btn: Gtk.ToggleButton) -> None:
        self._loop_enabled = btn.get_active()
        self._engine.set_loop(self._loop_enabled)

    def _on_set_a(self, _btn: Gtk.Button) -> None:
        st = self._engine.poll_state()
        self._ab_a = st.current_time
        self._btn_a.add_css_class("gv-ab-active")
        self._btn_ab_clear.set_sensitive(True)
        if self._ab_b is not None and self._ab_b > self._ab_a + 0.1:
            self._engine.set_ab_loop(True, self._ab_a, self._ab_b)
            self._toast(f"A-B Loop active: {fmt_time(self._ab_a)} → {fmt_time(self._ab_b)}")

    def _on_set_b(self, _btn: Gtk.Button) -> None:
        st = self._engine.poll_state()
        self._ab_b = st.current_time
        if self._ab_a is None:
            self._ab_a = 0.0
            self._btn_a.add_css_class("gv-ab-active")
        if self._ab_b <= self._ab_a + 0.1:
            self._toast("Point B must be after Point A")
            return
        self._btn_b.add_css_class("gv-ab-active")
        self._btn_ab_clear.set_sensitive(True)
        self._engine.set_ab_loop(True, self._ab_a, self._ab_b)
        self._toast(f"A-B Loop active: {fmt_time(self._ab_a)} → {fmt_time(self._ab_b)}")

    def _clear_ab_loop(self, silent: bool = False) -> None:
        self._ab_a = None
        self._ab_b = None
        self._btn_a.remove_css_class("gv-ab-active")
        self._btn_b.remove_css_class("gv-ab-active")
        self._btn_ab_clear.set_sensitive(False)
        self._engine.set_ab_loop(False, 0.0, 0.0)
        if not silent:
            self._toast("A-B Loop cleared")

    def _on_tempo_changed(self, scale: Gtk.Scale) -> None:
        val = scale.get_value()
        self._tempo_scale = val
        self._tempo_reset_btn.set_label(f"{int(round(val * 100))}%")
        self._engine.set_tempo_scale(val)

    def _set_transpose(self, st: int) -> None:
        st = max(-12, min(12, st))
        self._transpose = st
        self._engine.set_transpose(st)
        self._tr_lbl.set_label(f"{st:+d} st" if st != 0 else "0 st")
        self._transpose_pill.set_text(f"Transpose {st:+d} st")
        self._transpose_pill.set_visible(st != 0)

    def _on_volume_changed(self, scale: Gtk.Scale) -> None:
        v = scale.get_value()
        self._dsp_cfg.volume = v
        self._vol_lbl.set_text(f"{int(round(v * 100))}%")
        self._engine.set_dsp_config(self._dsp_cfg)
        self._save_settings()

    # ------------------------------------------------------------------ File Dialogs & DnD
    def _on_open_midi_clicked(self, _btn: Gtk.Button) -> None:
        dlg = Gtk.FileDialog(title="Open MIDI File")
        flt = Gtk.FileFilter()
        flt.set_name("MIDI Files (*.mid, *.midi)")
        flt.add_pattern("*.mid")
        flt.add_pattern("*.midi")
        flt.add_pattern("*.MID")
        flt.add_pattern("*.MIDI")
        store = Gio.ListStore.new(Gtk.FileFilter)
        store.append(flt)
        dlg.set_filters(store)
        dlg.open(self, None, self._on_open_midi_done)

    def _on_open_midi_done(self, dlg: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
        try:
            gfile = dlg.open_finish(res)
            if gfile and gfile.get_path():
                self.open_external_files([gfile.get_path()])
        except GLib.Error:
            pass

    def _on_add_folder_clicked(self, _btn: Optional[Gtk.Button] = None) -> None:
        dlg = Gtk.FileDialog(title="Select MIDI Folder")
        dlg.select_folder(self, None, self._on_add_folder_done)

    def _on_add_folder_done(self, dlg: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
        try:
            gfile = dlg.select_folder_finish(res)
            if gfile and gfile.get_path():
                folder = os.path.realpath(gfile.get_path())
                if folder not in self._midi_folders:
                    self._midi_folders.append(folder)
                    self._save_settings()
                self._rescan_library()
                self._tab_folders_btn.set_active(True)
                self._toast(f"Added folder: {os.path.basename(folder)}")
        except GLib.Error:
            pass

    def _on_load_custom_sf_clicked(self, _btn: Optional[Gtk.Button] = None) -> None:
        dlg = Gtk.FileDialog(title="Load SoundFont (.sf2 / .sf3)")
        flt = Gtk.FileFilter()
        flt.set_name("SoundFonts (*.sf2, *.sf3)")
        flt.add_pattern("*.sf2")
        flt.add_pattern("*.sf3")
        store = Gio.ListStore.new(Gtk.FileFilter)
        store.append(flt)
        dlg.set_filters(store)
        dlg.open(self, None, self._on_custom_sf_done)

    def _on_custom_sf_done(self, dlg: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
        try:
            gf = dlg.open_finish(res)
            if gf and gf.get_path():
                self._add_custom_sf_and_select(os.path.realpath(gf.get_path()))
        except GLib.Error:
            pass

    def _add_custom_sf_and_select(self, path: str) -> None:
        if path not in self._piano_sf_paths:
            label = os.path.splitext(os.path.basename(path))[0]
            self._piano_sfs.append((label, path))
            self._piano_sf_names.append(label)
            self._piano_sf_paths.append(path)
            self._piano_sf_dd.set_model(Gtk.StringList.new(self._piano_sf_names))
        self._piano_sf_dd.set_selected(self._piano_sf_paths.index(path))
        self._switch_piano_soundfont(path)

    def _on_load_custom_plugin_clicked(self, _btn: Optional[Gtk.Button] = None) -> None:
        dlg = Gtk.FileDialog(title="Load VST3 or CLAP Plugin")
        flt = Gtk.FileFilter()
        flt.set_name("Audio Plugins (*.vst3, *.clap)")
        flt.add_pattern("*.clap")
        flt.add_pattern("*.vst3")
        store = Gio.ListStore.new(Gtk.FileFilter)
        store.append(flt)
        dlg.set_filters(store)
        dlg.open(self, None, self._on_custom_plugin_done)

    def _on_custom_plugin_done(self, dlg: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
        try:
            gf = dlg.open_finish(res)
            if gf and gf.get_path():
                self._register_and_load_plugin(os.path.realpath(gf.get_path()))
        except GLib.Error:
            pass

    def _register_and_load_plugin(self, path: str) -> None:
        entries = self._engine.inspect_plugin_file(path)
        if not entries:
            self._toast("Could not load plugin (incompatible or invalid .vst3/.clap)")
            return
        added_inst = None
        added_fx = None
        for ent in entries:
            if ent.is_instrument and all((e.path, e.plugin_index) != (ent.path, ent.plugin_index) for e in self._inst_plugins):
                self._inst_plugins.append(ent)
                added_inst = ent
            if ent.is_fx and all((e.path, e.plugin_index) != (ent.path, ent.plugin_index) for e in self._fx_plugins):
                self._fx_plugins.append(ent)
                added_fx = ent

        if added_inst:
            self._inst_dd.set_model(
                Gtk.StringList.new(["Off — Use Studio SoundFonts"] + [p.display_name for p in self._inst_plugins])
            )
            self._inst_dd.set_selected(self._inst_plugins.index(added_inst) + 1)
        if added_fx and not added_inst:
            self._fx_dd.set_model(
                Gtk.StringList.new(["Built-in Hadamard FDN Hall"] + [p.display_name for p in self._fx_plugins])
            )
            self._fx_dd.set_selected(self._fx_plugins.index(added_fx) + 1)

    def open_external_files(self, paths: List[str]) -> None:
        midi_paths: List[str] = []
        first_audio = None
        first_sheet = None
        for raw_p in paths:
            p = os.path.realpath(raw_p)
            low = p.lower()
            if low.endswith((".clap", ".vst3")) and os.path.exists(p):
                self._register_and_load_plugin(p)
            elif low.endswith((".sf2", ".sf3")) and os.path.isfile(p):
                self._add_custom_sf_and_select(p)
            elif low.endswith(AUDIO_EXTS) and os.path.isfile(p):
                if first_audio is None:
                    first_audio = p
            elif low.endswith(".pdf") and os.path.isfile(p):
                if first_sheet is None:
                    first_sheet = p
            elif low.endswith((".mid", ".midi")) and os.path.isfile(p):
                midi_paths.append(p)

        if midi_paths:
            for extra in reversed(midi_paths[1:]):
                self._record_recent_midi(extra)
            first_midi = midi_paths[0]
            if self._sidebar_mode == "folders" and all(e.filepath != first_midi for e in self._folder_entries):
                self._tab_recent_btn.set_active(True)
            self._load_song_path(first_midi, autoplay=True)
        elif first_audio is not None:
            self._open_ai_transcriber_dialog(initial_audio_path=first_audio)
        elif first_sheet is not None:
            self._open_pdf_omr_dialog(initial_pdf_path=first_sheet)

    def _setup_dnd(self) -> None:
        drop = Gtk.DropTarget.new(Gdk.FileList, Gdk.DragAction.COPY)
        drop.connect("drop", self._on_drop_files)
        self.add_controller(drop)

    def _on_drop_files(self, _target: Gtk.DropTarget, value: Gdk.FileList, _x: float, _y: float) -> bool:
        files = value.get_files()
        paths = [f.get_path() for f in files if f.get_path()]
        if paths:
            self.open_external_files(paths)
            return True
        return False

    # ------------------------------------------------------------------ Export Audio
    def _on_export_clicked(self, _btn: Optional[Gtk.Button] = None) -> None:
        if not self._current_midi:
            self._toast("Load a MIDI piece first before exporting")
            return

        dlg = Adw.Dialog(title="Export Studio Master Audio")
        dlg.set_content_width(420)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.set_margin_top(18)
        box.set_margin_bottom(18)
        box.set_margin_start(18)
        box.set_margin_end(18)

        hdr = Gtk.Label(label=f"Render “{self._current_midi.title}”")
        hdr.add_css_class("gv-song-title")
        hdr.set_ellipsize(Pango.EllipsizeMode.END)
        box.append(hdr)

        sub = Gtk.Label(label="Uses current SoundFonts, VST3/CLAP plugins, Humanizer & Studio Mastering at 48 kHz.")
        sub.add_css_class("gv-song-meta")
        sub.set_wrap(True)
        box.append(sub)

        formats = [
            ("FLAC Lossless (24-bit / 48 kHz)", "flac", ".flac"),
            ("WAV Studio Master (24-bit / 48 kHz)", "wav24", ".wav"),
            ("MP3 High Quality (320 kbps)", "mp3", ".mp3"),
        ]
        fmt_dd = Gtk.DropDown.new_from_strings([f[0] for f in formats])
        box.append(fmt_dd)

        progress_bar = Gtk.ProgressBar()
        progress_bar.set_show_text(True)
        progress_bar.set_visible(False)
        box.append(progress_bar)

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        btn_row.set_halign(Gtk.Align.END)
        cancel_btn = Gtk.Button(label="Cancel")
        cancel_btn.connect("clicked", lambda _b: dlg.close())
        render_btn = Gtk.Button(label="Choose Output & Render")
        render_btn.add_css_class("suggested-action")
        btn_row.append(cancel_btn)
        btn_row.append(render_btn)
        box.append(btn_row)

        def on_render_click(_b: Gtk.Button) -> None:
            sel = int(fmt_dd.get_selected())
            _, fmt_code, ext = formats[sel]
            fdlg = Gtk.FileDialog(title="Save Rendered Audio")
            base_name = os.path.splitext(os.path.basename(self._current_midi.filepath))[0] + ext
            fdlg.set_initial_name(base_name)

            def on_save_done(d: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
                try:
                    gf = d.save_finish(res)
                    if not gf or not gf.get_path():
                        return
                    out_path = gf.get_path()
                    if not out_path.lower().endswith(ext):
                        out_path += ext
                except GLib.Error:
                    return

                render_btn.set_sensitive(False)
                fmt_dd.set_sensitive(False)
                progress_bar.set_visible(True)
                progress_bar.set_fraction(0.02)
                progress_bar.set_text("Rendering studio master...")

                def worker() -> None:
                    try:
                        def on_prog(p: float) -> None:
                            GLib.idle_add(progress_bar.set_fraction, p)

                        self._engine.export_audio(out_path, fmt_code, on_prog)
                        GLib.idle_add(on_success, out_path)
                    except Exception as exc:
                        GLib.idle_add(on_error, str(exc))

                def on_success(path: str) -> None:
                    dlg.close()
                    self._toast(f"Exported: {os.path.basename(path)}", timeout=5)

                def on_error(err_msg: str) -> None:
                    render_btn.set_sensitive(True)
                    fmt_dd.set_sensitive(True)
                    progress_bar.set_visible(False)
                    self._toast(f"Export failed: {err_msg}", timeout=6)

                threading.Thread(target=worker, daemon=True).start()

            fdlg.save(self, None, on_save_done)

        render_btn.connect("clicked", on_render_click)
        dlg.set_child(box)
        dlg.present(self)

    # ------------------------------------------------------------------ Studio Assets & Add-ons Manager
    def _refresh_soundfonts_and_plugins(self) -> None:
        self._piano_sfs, self._gm_sfs = discover_soundfonts()
        self._piano_sf_names = [n for n, _ in self._piano_sfs]
        self._piano_sf_paths = [p for _, p in self._piano_sfs]
        self._gm_sf_names = [n for n, _ in self._gm_sfs]
        self._gm_sf_paths = [p for _, p in self._gm_sfs]

        self._inst_plugins, self._fx_plugins = discover_plugins(self._engine)

        self._updating_ui = True
        try:
            self._piano_sf_dd.set_model(Gtk.StringList.new(self._piano_sf_names or ["None"]))
            if self._active_piano_sf in self._piano_sf_paths:
                self._piano_sf_dd.set_selected(self._piano_sf_paths.index(self._active_piano_sf))
            elif self._piano_sf_paths:
                self._active_piano_sf = self._piano_sf_paths[0]
                self._piano_sf_dd.set_selected(0)
                self._engine.set_piano_soundfont(self._active_piano_sf)
                if not self._active_global_inst:
                    self._now_badge_lbl.set_text(self._short_sf_name(self._active_piano_sf))

            self._gm_sf_dd.set_model(Gtk.StringList.new(self._gm_sf_names or ["None"]))
            if self._active_gm_sf in self._gm_sf_paths:
                self._gm_sf_dd.set_selected(self._gm_sf_paths.index(self._active_gm_sf))
            elif self._gm_sf_paths:
                self._active_gm_sf = self._gm_sf_paths[0]
                self._gm_sf_dd.set_selected(0)
                self._engine.set_gm_soundfont(self._active_gm_sf)

            self._inst_dd.set_model(
                Gtk.StringList.new(["Off — Use Studio SoundFonts"] + [p.display_name for p in self._inst_plugins])
            )
            if self._active_global_inst:
                inst_idx = next(
                    (i for i, e in enumerate(self._inst_plugins) if (e.path, e.plugin_index) == self._active_global_inst),
                    -1,
                )
                self._inst_dd.set_selected(inst_idx + 1 if inst_idx >= 0 else 0)

            self._fx_dd.set_model(
                Gtk.StringList.new(["Built-in Hadamard FDN Hall"] + [p.display_name for p in self._fx_plugins])
            )
            if self._active_master_fx:
                fx_idx = next(
                    (i for i, e in enumerate(self._fx_plugins) if (e.path, e.plugin_index) == self._active_master_fx),
                    -1,
                )
                self._fx_dd.set_selected(fx_idx + 1 if fx_idx >= 0 else 0)
        finally:
            self._updating_ui = False

        if self._current_midi:
            self._rebuild_tracks_panel(self._current_midi)

    def _open_user_data_folder(self) -> None:
        path = get_user_data_dir()
        os.makedirs(path, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(path)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as exc:
            self._toast(f"Folder: {path} ({exc})")

    def _open_assets_manager_dialog(self) -> Adw.Window:
        win = Adw.Window(title="Studio Assets & Auto-Setup Manager")
        win.set_transient_for(self)
        win.set_modal(True)
        win.set_default_size(700, 640)

        tv = Adw.ToolbarView()
        hb = Adw.HeaderBar()
        tv.add_top_bar(hb)

        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        outer.set_margin_top(14)
        outer.set_margin_bottom(14)
        outer.set_margin_start(16)
        outer.set_margin_end(16)

        # Quick-start banner
        banner = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        banner.add_css_class("gv-track-card")
        banner_txt = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        banner_txt.set_hexpand(True)
        b_title = Gtk.Label(label="1-Click Starter Pack (Concert Piano + GM SoundFonts + Dragonfly Reverb + Sheet PDF)")
        b_title.add_css_class("gv-song-title")
        b_title.set_halign(Gtk.Align.START)
        b_sub = Gtk.Label(
            label=f"Downloads free add-ons directly into: {get_user_data_dir()}"
        )
        b_sub.add_css_class("gv-song-meta")
        b_sub.set_halign(Gtk.Align.START)
        b_sub.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        banner_txt.append(b_title)
        banner_txt.append(b_sub)
        banner.append(banner_txt)

        rec_btn = Gtk.Button(label="Install Recommended Pack")
        rec_btn.add_css_class("suggested-action")
        banner.append(rec_btn)
        outer.append(banner)

        scroll = Gtk.ScrolledWindow()
        scroll.set_vexpand(True)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)

        list_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        scroll.set_child(list_box)
        outer.append(scroll)

        status_lbl = Gtk.Label(label="Ready — choose any component below or install the Recommended Pack.")
        status_lbl.add_css_class("gv-song-meta")
        status_lbl.set_halign(Gtk.Align.START)
        status_lbl.set_ellipsize(Pango.EllipsizeMode.END)
        outer.append(status_lbl)

        prog_bar = Gtk.ProgressBar()
        prog_bar.set_fraction(0.0)
        prog_bar.set_visible(False)
        outer.append(prog_bar)

        footer = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        open_dir_btn = Gtk.Button(label="Open Downloads Folder")
        open_dir_btn.connect("clicked", lambda _b: self._open_user_data_folder())
        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        cancel_dl_btn = Gtk.Button(label="Cancel Download")
        cancel_dl_btn.set_sensitive(False)
        close_btn = Gtk.Button(label="Close")
        close_btn.connect("clicked", lambda _b: win.close())
        footer.append(open_dir_btn)
        footer.append(spacer)
        footer.append(cancel_dl_btn)
        footer.append(close_btn)
        outer.append(footer)

        cat_titles = [
            ("piano_soundfont", "CONCERT PIANO SOUNDFONTS (SOLO GRAND PIANOS)"),
            ("soundfont", "ORCHESTRA & GENERAL MIDI SOUNDFONTS"),
            ("plugin", "VST3 & CLAP AUDIO PLUGINS"),
            ("sheet", "SHEET MUSIC PDF ENGRAVER"),
            ("ai_runtime", "AI AUDIO → MIDI ENGINE (MP3 TO MIDI)"),
            ("ai_model", "AI NEURAL CHECKPOINTS (OPTIONAL HIGHEST ACCURACY)"),
        ]

        row_controls: Dict[str, Tuple[Gtk.Label, Gtk.Button]] = {}
        dl_state: Dict[str, object] = {"busy": False, "cancel": None}

        def refresh_badges() -> None:
            for spec in ASSET_CATALOG:
                badge, btn = row_controls[spec.key]
                inst = is_asset_installed(spec.key)
                if inst:
                    badge.set_text("Installed")
                    badge.add_css_class("gv-pedal-active")
                    btn.set_label("Reinstall" if spec.category != "ai_runtime" else "Installed")
                    btn.set_sensitive(not bool(dl_state["busy"]) and spec.category != "ai_runtime")
                else:
                    badge.set_text("Not Installed")
                    badge.remove_css_class("gv-pedal-active")
                    btn.set_label("Download")
                    btn.set_sensitive(not bool(dl_state["busy"]))
            any_rec_missing = any(a.recommended and not is_asset_installed(a.key) for a in ASSET_CATALOG)
            rec_btn.set_sensitive((not bool(dl_state["busy"])) and any_rec_missing)
            if not any_rec_missing:
                rec_btn.set_label("Recommended Pack Installed")

        def start_job(title: str, fn: Callable[[Callable[[float, str], None], threading.Event], object]) -> None:
            if dl_state["busy"]:
                return
            cancel_ev = threading.Event()
            dl_state["busy"] = True
            dl_state["cancel"] = cancel_ev
            cancel_dl_btn.set_sensitive(True)
            prog_bar.set_visible(True)
            prog_bar.set_fraction(0.02)
            status_lbl.set_text(f"Starting {title}...")
            refresh_badges()

            def on_prog(p: float, msg: str) -> None:
                GLib.idle_add(prog_bar.set_fraction, max(0.0, min(1.0, float(p))))
                GLib.idle_add(status_lbl.set_text, str(msg))

            def worker() -> None:
                try:
                    fn(on_prog, cancel_ev)
                    GLib.idle_add(on_done, title, None)
                except Exception as exc:
                    GLib.idle_add(on_done, title, str(exc))

            def on_done(job_title: str, err: Optional[str]) -> None:
                dl_state["busy"] = False
                dl_state["cancel"] = None
                cancel_dl_btn.set_sensitive(False)
                self._refresh_soundfonts_and_plugins()
                refresh_badges()
                if err:
                    prog_bar.set_fraction(0.0)
                    status_lbl.set_text(f"{job_title}: {err}")
                    self._toast(f"{job_title}: {err}", timeout=5)
                else:
                    prog_bar.set_fraction(1.0)
                    status_lbl.set_text(f"{job_title} ready!")
                    self._toast(f"{job_title} installed cleanly!", timeout=4)

            threading.Thread(target=worker, daemon=True).start()

        for cat_key, cat_hdr in cat_titles:
            items = [a for a in ASSET_CATALOG if a.category == cat_key]
            if not items:
                continue
            hdr = Gtk.Label(label=cat_hdr)
            hdr.add_css_class("gv-section-label")
            hdr.set_halign(Gtk.Align.START)
            hdr.set_margin_top(4)
            list_box.append(hdr)

            for spec in items:
                card = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
                card.add_css_class("gv-track-card")

                info_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
                info_box.set_hexpand(True)
                top_line = Gtk.Label(label=f"{spec.name}  •  ~{spec.size_mb} MB  •  {spec.license_name}")
                top_line.add_css_class("gv-song-title")
                top_line.set_halign(Gtk.Align.START)
                desc_line = Gtk.Label(label=spec.description)
                desc_line.add_css_class("gv-song-meta")
                desc_line.set_halign(Gtk.Align.START)
                desc_line.set_wrap(True)
                info_box.append(top_line)
                info_box.append(desc_line)
                card.append(info_box)

                badge = Gtk.Label(label="")
                badge.add_css_class("gv-stat-pill")
                btn = Gtk.Button(label="Download")
                btn.connect(
                    "clicked",
                    lambda _b, k=spec.key, nm=spec.name: start_job(
                        nm, lambda cb, ev, key=k: install_asset(key, progress_cb=cb, cancel_event=ev)
                    ),
                )
                card.append(badge)
                card.append(btn)
                list_box.append(card)
                row_controls[spec.key] = (badge, btn)

        rec_btn.connect(
            "clicked",
            lambda _b: start_job("Recommended Pack", lambda cb, ev: install_recommended_pack(cb, ev)),
        )
        cancel_dl_btn.connect(
            "clicked",
            lambda _b: dl_state["cancel"].set() if isinstance(dl_state.get("cancel"), threading.Event) else None,
        )

        refresh_badges()
        tv.set_content(outer)
        win.set_content(tv)
        win.present()
        return win

    def _open_pdf_omr_dialog(self, initial_pdf_path: Optional[str] = None) -> Optional[Adw.Dialog]:
        if not os.path.isfile(OMR_WORKER):
            self._toast("PDF Sheet-to-MIDI worker script missing")
            return None
        omr_py = resolve_omr_python()
        if not omr_py:
            dlg_missing = Adw.AlertDialog(
                heading="AI PDF Sheet-to-MIDI Engine Not Installed Yet",
                body="Click 'Open Setup Manager' and install 'AI PDF Sheet-to-MIDI Engine (HOMR Neural OMR)' (~450 MB, auto-detects NVIDIA GPU or CPU).",
            )
            dlg_missing.add_response("cancel", "Cancel")
            dlg_missing.add_response("install", "Open Setup Manager")
            dlg_missing.set_response_appearance("install", Adw.ResponseAppearance.SUGGESTED)
            dlg_missing.connect(
                "response",
                lambda _d, resp: self._open_assets_manager_dialog() if resp == "install" else None,
            )
            dlg_missing.present(self)
            return None

        dlg = Adw.Dialog(title="AI PDF Sheet Music → MIDI Studio")
        dlg.set_content_width(520)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        box.set_margin_top(18)
        box.set_margin_bottom(18)
        box.set_margin_start(18)
        box.set_margin_end(18)

        hdr_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        hdr = Gtk.Label(label="Neural OMR (HOMR + Bar-Locked Precision MIDI)")
        hdr.add_css_class("gv-song-title")
        hdr.set_hexpand(True)
        hdr.set_halign(Gtk.Align.START)
        gpu_badge = Gtk.Label(label="Checking OMR...")
        gpu_badge.add_css_class("gv-now-badge")
        hdr_row.append(hdr)
        hdr_row.append(gpu_badge)
        box.append(hdr_row)

        def fetch_omr_hw() -> None:
            txt = "CPU (ONNX)"
            try:
                out = subprocess.check_output([_get_omr_python(), OMR_WORKER, "--omr-info"], text=True, timeout=8)
                info = json.loads(out.strip())
                if info.get("display_label"):
                    txt = str(info["display_label"])
            except Exception:
                pass
            GLib.idle_add(gpu_badge.set_text, txt)

        threading.Thread(target=fetch_omr_hw, daemon=True).start()

        state: Dict[str, Optional[str]] = {
            "sheet": initial_pdf_path,
            "output": (os.path.splitext(initial_pdf_path)[0] + "_OMR.mid") if initial_pdf_path else None,
        }
        proc_holder: Dict[str, Optional[subprocess.Popen]] = {"proc": None}

        in_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        in_lbl = Gtk.Label(
            label=os.path.basename(initial_pdf_path) if initial_pdf_path else "No PDF or sheet image selected"
        )
        in_lbl.add_css_class("gv-stat-pill")
        in_lbl.set_hexpand(True)
        in_lbl.set_halign(Gtk.Align.FILL)
        in_lbl.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        choose_in_btn = Gtk.Button(label="Choose PDF/Image...")
        in_row.append(in_lbl)
        in_row.append(choose_in_btn)
        box.append(in_row)

        out_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        out_lbl = Gtk.Label(
            label=os.path.basename(state["output"]) if state["output"] else "Output MIDI: Auto (_OMR.mid)"
        )
        out_lbl.add_css_class("gv-stat-pill")
        out_lbl.set_hexpand(True)
        out_lbl.set_halign(Gtk.Align.FILL)
        out_lbl.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        choose_out_btn = Gtk.Button(label="Output .mid...")
        out_row.append(out_lbl)
        out_row.append(choose_out_btn)
        box.append(out_row)

        detected_lbl = Gtk.Label(label="")
        detected_lbl.add_css_class("gv-song-meta")
        detected_lbl.set_halign(Gtk.Align.START)
        detected_lbl.set_ellipsize(Pango.EllipsizeMode.END)
        detected_lbl.set_visible(False)
        box.append(detected_lbl)

        # Tempo, Key & Page Range controls (spin/dropdown created early so inspector can update preview)
        bpm_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        auto_bpm_sw = Gtk.Switch(active=True)
        auto_bpm_lbl = Gtk.Label(label="Auto Tempo (BPM from score)")
        auto_bpm_lbl.set_hexpand(True)
        auto_bpm_lbl.set_halign(Gtk.Align.START)
        bpm_spin = Gtk.SpinButton.new_with_range(30, 260, 1)
        bpm_spin.set_value(100)
        bpm_spin.set_sensitive(False)
        auto_bpm_sw.connect("notify::active", lambda sw, _p: bpm_spin.set_sensitive(not sw.get_active()))
        bpm_row.append(auto_bpm_lbl)
        bpm_row.append(auto_bpm_sw)
        bpm_row.append(bpm_spin)
        box.append(bpm_row)

        key_choices = [
            "Auto (From Score)",
            "C Major", "G Major", "D Major", "A Major", "E Major", "B Major", "F# Major",
            "F Major", "Bb Major", "Eb Major", "Ab Major", "Db Major", "Gb Major",
            "A Minor", "E Minor", "B Minor", "F# Minor", "C# Minor", "G# Minor",
            "D Minor", "G Minor", "C Minor", "F Minor", "Bb Minor", "Eb Minor",
        ]
        key_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        key_lbl = Gtk.Label(label="Key Signature")
        key_lbl.set_hexpand(True)
        key_lbl.set_halign(Gtk.Align.START)
        key_dd = Gtk.DropDown.new_from_strings(key_choices)
        key_row.append(key_lbl)
        key_row.append(key_dd)
        box.append(key_row)

        pages_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        pages_lbl = Gtk.Label(label="Pages (blank = All, or e.g. 1-4)")
        pages_lbl.set_hexpand(True)
        pages_lbl.set_halign(Gtk.Align.START)
        pages_entry = Gtk.Entry()
        pages_entry.set_placeholder_text("All")
        pages_entry.set_width_chars(10)
        pages_row.append(pages_lbl)
        pages_row.append(pages_entry)
        box.append(pages_row)

        def inspect_sheet(sheet_path: str) -> None:
            GLib.idle_add(detected_lbl.set_visible, True)
            GLib.idle_add(detected_lbl.set_text, "Inspecting printed tempo, key & meter...")

            def _bg() -> None:
                parts_txt: List[str] = []
                det_bpm: Optional[float] = None
                try:
                    out = subprocess.check_output(
                        [_get_omr_python(), OMR_WORKER, "--inspect-sheet", sheet_path],
                        text=True,
                        timeout=12,
                    )
                    info = json.loads(out.strip().splitlines()[-1])
                    if info.get("bpm"):
                        det_bpm = float(info["bpm"])
                        parts_txt.append(f"{det_bpm:g} BPM")
                    if info.get("key_label"):
                        parts_txt.append(str(info["key_label"]))
                    elif info.get("key_mode"):
                        parts_txt.append(f"Mode: {str(info['key_mode']).title()}")
                    if info.get("time_sig"):
                        parts_txt.append(str(info["time_sig"]))
                    if info.get("total_pages"):
                        pg_n = int(info["total_pages"])
                        parts_txt.append(f"{pg_n} page{'s' if pg_n != 1 else ''}")
                except Exception:
                    pass

                def _apply() -> None:
                    if det_bpm is not None and auto_bpm_sw.get_active():
                        bpm_spin.set_value(det_bpm)
                    if parts_txt:
                        suffix = "" if det_bpm is not None else " (no printed BPM — adjust manually if needed)"
                        detected_lbl.set_text("Detected: " + " • ".join(parts_txt) + suffix)
                    else:
                        detected_lbl.set_text("No printed tempo/key metadata detected (adjust manually if needed)")
                    detected_lbl.set_visible(True)

                GLib.idle_add(_apply)

            threading.Thread(target=_bg, daemon=True).start()

        if initial_pdf_path and os.path.isfile(initial_pdf_path):
            inspect_sheet(initial_pdf_path)

        def on_pick_sheet(_b: Gtk.Button) -> None:
            fd = Gtk.FileDialog(title="Select Sheet Music PDF or Image")
            flt = Gtk.FileFilter()
            flt.set_name("Sheet Music (PDF, PNG, JPG, WebP, TIFF)")
            for pat in ("*.pdf", "*.PDF", "*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp", "*.tif", "*.tiff"):
                flt.add_pattern(pat)
            store = Gio.ListStore.new(Gtk.FileFilter)
            store.append(flt)
            fd.set_filters(store)

            def done(d: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
                try:
                    gf = d.open_finish(res)
                    if gf and gf.get_path():
                        p = os.path.realpath(gf.get_path())
                        state["sheet"] = p
                        in_lbl.set_text(os.path.basename(p))
                        state["output"] = os.path.splitext(p)[0] + "_OMR.mid"
                        out_lbl.set_text(os.path.basename(state["output"]))
                        inspect_sheet(p)
                except GLib.Error:
                    pass

            fd.open(self, None, done)

        def on_pick_out(_b: Gtk.Button) -> None:
            fd = Gtk.FileDialog(title="Save Recognized MIDI As")
            base_n = os.path.basename(state["output"] or "Sheet_OMR.mid")
            fd.set_initial_name(base_n)

            def done(d: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
                try:
                    gf = d.save_finish(res)
                    if gf and gf.get_path():
                        p = gf.get_path()
                        if not p.lower().endswith((".mid", ".midi")):
                            p += ".mid"
                        state["output"] = p
                        out_lbl.set_text(os.path.basename(p))
                except GLib.Error:
                    pass

            fd.save(self, None, done)

        choose_in_btn.connect("clicked", on_pick_sheet)
        choose_out_btn.connect("clicked", on_pick_out)

        hw_modes = [
            ("Auto (GPU if available, else CPU)", "auto"),
            ("Force GPU (ONNX CUDA / ROCm)", "gpu"),
            ("CPU Only", "cpu"),
        ]
        hw_dd = Gtk.DropDown.new_from_strings([h[0] for h in hw_modes])
        box.append(hw_dd)

        scan_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        scan_lbl = Gtk.Label(label="Enhance Scanned / Photo Sheet Lighting")
        scan_lbl.set_hexpand(True)
        scan_lbl.set_halign(Gtk.Align.START)
        scan_sw = Gtk.Switch(active=False)
        scan_row.append(scan_lbl)
        scan_row.append(scan_sw)
        box.append(scan_row)

        xml_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        xml_lbl = Gtk.Label(label="Also save editable MusicXML (.musicxml)")
        xml_lbl.set_hexpand(True)
        xml_lbl.set_halign(Gtk.Align.START)
        xml_sw = Gtk.Switch(active=True)
        xml_row.append(xml_lbl)
        xml_row.append(xml_sw)
        box.append(xml_row)

        stage_lbl = Gtk.Label(label="")
        stage_lbl.add_css_class("gv-song-meta")
        stage_lbl.set_halign(Gtk.Align.START)
        stage_lbl.set_xalign(0.0)
        stage_lbl.set_wrap(True)
        stage_lbl.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        stage_lbl.set_max_width_chars(64)
        stage_lbl.set_visible(False)
        box.append(stage_lbl)

        prog_bar = Gtk.ProgressBar()
        prog_bar.set_fraction(0.0)
        prog_bar.set_visible(False)
        box.append(prog_bar)

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        btn_row.set_halign(Gtk.Align.END)
        cancel_btn = Gtk.Button(label="Cancel")
        run_btn = Gtk.Button(label="Convert Sheet → MIDI")
        run_btn.add_css_class("suggested-action")
        btn_row.append(cancel_btn)
        btn_row.append(run_btn)
        box.append(btn_row)

        def on_cancel(_b: Gtk.Button) -> None:
            p = proc_holder["proc"]
            if p is not None and p.poll() is None:
                p.terminate()
            dlg.close()

        def on_run(_b: Gtk.Button) -> None:
            sh_p = state["sheet"]
            if not sh_p or not os.path.isfile(sh_p):
                self._toast("Please choose a PDF or sheet image first")
                return
            out_p = state["output"] or (os.path.splitext(sh_p)[0] + "_OMR.mid")
            hw_val = hw_modes[int(hw_dd.get_selected())][1]
            cmd = [
                _get_omr_python(),
                OMR_WORKER,
                sh_p,
                out_p,
                "--device",
                hw_val,
                "--json-progress",
            ]
            if not auto_bpm_sw.get_active():
                cmd.extend(["--bpm", str(int(bpm_spin.get_value()))])
            k_sel = int(key_dd.get_selected())
            if k_sel > 0:
                cmd.extend(["--key", key_choices[k_sel]])
            pg = pages_entry.get_text().strip()
            if pg:
                cmd.extend(["--pages", pg])
            if scan_sw.get_active():
                cmd.append("--enhance-scan")
            if xml_sw.get_active():
                cmd.append("--musicxml")

            run_btn.set_sensitive(False)
            choose_in_btn.set_sensitive(False)
            choose_out_btn.set_sensitive(False)
            stage_lbl.set_visible(True)
            prog_bar.set_visible(True)
            prog_bar.set_fraction(0.04)
            stage_lbl.set_text("Starting Neural OMR worker...")

            def worker() -> None:
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        bufsize=1,
                    )
                    proc_holder["proc"] = proc
                    final_summary = None
                    err_msg = None

                    if proc.stdout:
                        for line in proc.stdout:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                msg = json.loads(line)
                            except Exception:
                                continue
                            mtype = msg.get("type")
                            if mtype == "progress":
                                GLib.idle_add(prog_bar.set_fraction, float(msg.get("progress", 0.0)))
                                GLib.idle_add(stage_lbl.set_text, str(msg.get("stage", "")))
                            elif mtype == "done":
                                final_summary = msg
                            elif mtype == "error":
                                err_msg = msg.get("error", "Unknown OMR conversion error")

                    rc = proc.wait()
                    if err_msg:
                        GLib.idle_add(on_fail, err_msg)
                    elif rc != 0:
                        stderr_txt = proc.stderr.read() if proc.stderr else ""
                        GLib.idle_add(on_fail, stderr_txt[-300:] or f"OMR worker exited with code {rc}")
                    elif final_summary:
                        GLib.idle_add(on_done, final_summary)
                except Exception as exc:
                    GLib.idle_add(on_fail, str(exc))

            def on_done(summary: dict) -> None:
                dlg.close()
                mid_path = summary["output_midi"]
                notes_n = summary.get("notes", 0)
                bars_n = summary.get("measures", 0)
                sec = summary.get("elapsed_sec", 0.0)
                key_disp = summary.get("key_label") or summary.get("key", "")
                bpm_disp = summary.get("bpm", "")
                self.open_external_files([mid_path])
                self._toast(
                    f"PDF → MIDI: {notes_n} notes, {bars_n} bars ({key_disp}, {bpm_disp} BPM) in {sec}s",
                    timeout=5,
                )

            def on_fail(err: str) -> None:
                run_btn.set_sensitive(True)
                choose_in_btn.set_sensitive(True)
                choose_out_btn.set_sensitive(True)
                stage_lbl.set_text(f"Error: {err}")
                self._toast(f"PDF → MIDI failed: {err}", timeout=6)

            threading.Thread(target=worker, daemon=True).start()

        cancel_btn.connect("clicked", on_cancel)
        run_btn.connect("clicked", on_run)
        dlg.set_child(outer_box)
        dlg.present(self)
        return dlg

    # ------------------------------------------------------------------ AI Audio Transcriber
    def _open_ai_transcriber_dialog(self, initial_audio_path: Optional[str] = None) -> None:
        if not os.path.isfile(AI_WORKER) and not os.path.isfile(MUSCRIPTOR_WORKER):
            self._toast("AI Transcriber worker script missing")
            return
        ai_py = resolve_ai_python()
        mus_py = resolve_muscriptor_python()
        if not ai_py and not mus_py:
            dlg_missing = Adw.AlertDialog(
                heading="AI Audio-to-MIDI Engine Not Installed Yet",
                body="Open Setup Manager and install MuScriptor 1.3B or the AI Audio-to-MIDI Engine (auto-detects NVIDIA GPU or CPU).",
            )
            dlg_missing.add_response("cancel", "Cancel")
            dlg_missing.add_response("install", "Open Setup Manager")
            dlg_missing.set_response_appearance("install", Adw.ResponseAppearance.SUGGESTED)
            dlg_missing.connect(
                "response",
                lambda _d, resp: self._open_assets_manager_dialog() if resp == "install" else None,
            )
            dlg_missing.present(self)
            return

        dlg = Adw.Dialog(title="AI Audio → MIDI Studio")
        dlg.set_content_width(580)

        outer_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)

        body_scroll = Gtk.ScrolledWindow()
        body_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        body_scroll.set_propagate_natural_height(True)
        body_scroll.set_max_content_height(600)
        body_scroll.set_vexpand(True)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.set_margin_top(18)
        box.set_margin_bottom(12)
        box.set_margin_start(18)
        box.set_margin_end(18)
        body_scroll.set_child(box)
        outer_box.append(body_scroll)

        # Hardware Status Row
        hdr_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        title_lbl = Gtk.Label(label="Neural Audio-to-MIDI Transcription")
        title_lbl.add_css_class("gv-song-title")
        title_lbl.set_hexpand(True)
        title_lbl.set_halign(Gtk.Align.START)
        gpu_badge = Gtk.Label(label="Detecting Hardware...")
        gpu_badge.add_css_class("gv-now-badge")
        hdr_row.append(title_lbl)
        hdr_row.append(gpu_badge)
        box.append(hdr_row)

        def fetch_gpu() -> None:
            txt = "CPU Mode (Auto)"
            try:
                if ai_py and os.path.isfile(AI_WORKER):
                    out = subprocess.check_output([ai_py, AI_WORKER, "--gpu-info"], text=True, timeout=6)
                    info = json.loads(out.strip())
                    ap = info.get("auto_profile") or {}
                    if ap.get("badge_text"):
                        txt = str(ap["badge_text"])
                    elif info.get("cuda_available") or info.get("rocm_available"):
                        vendor = str(info.get("gpu_vendor", "GPU"))
                        name = str(info.get("device_name", "")).replace("NVIDIA GeForce ", "")
                        vram = info.get("vram_mb", 0)
                        txt = f"{vendor} ({name}) • {vram} MB"
                    elif info.get("igpu_available"):
                        txt = f"Integrated GPU • {info.get('device_name', '')}"
                elif mus_py and os.path.isfile(MUSCRIPTOR_WORKER):
                    out = subprocess.check_output([mus_py, MUSCRIPTOR_WORKER, "--check-auth"], text=True, timeout=6)
                    info = json.loads(out.strip())
                    if info.get("device_label"):
                        txt = str(info["device_label"])
            except Exception:
                pass
            GLib.idle_add(gpu_badge.set_text, txt)

        threading.Thread(target=fetch_gpu, daemon=True).start()

        # Audio file selection
        state: Dict[str, Optional[str]] = {
            "audio": initial_audio_path,
            "output": (os.path.splitext(initial_audio_path)[0] + "_AI.mid") if initial_audio_path else None,
        }
        proc_holder: Dict[str, Optional[subprocess.Popen]] = {"proc": None}

        in_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        in_lbl = Gtk.Label(
            label=os.path.basename(initial_audio_path) if initial_audio_path else "No audio file selected"
        )
        in_lbl.add_css_class("gv-stat-pill")
        in_lbl.set_hexpand(True)
        in_lbl.set_halign(Gtk.Align.FILL)
        in_lbl.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        in_lbl.set_max_width_chars(42)
        choose_in_btn = Gtk.Button(label="Choose Audio...")
        in_row.append(in_lbl)
        in_row.append(choose_in_btn)
        box.append(in_row)

        out_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        out_lbl = Gtk.Label(
            label=os.path.basename(state["output"]) if state["output"] else "Output MIDI: Auto (_AI.mid)"
        )
        out_lbl.add_css_class("gv-song-meta")
        out_lbl.set_hexpand(True)
        out_lbl.set_halign(Gtk.Align.START)
        out_lbl.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        out_lbl.set_max_width_chars(42)
        choose_out_btn = Gtk.Button(label="Save As...")
        out_row.append(out_lbl)
        out_row.append(choose_out_btn)
        box.append(out_row)

        def on_pick_audio(_b: Gtk.Button) -> None:
            fd = Gtk.FileDialog(title="Select Audio File (.mp3, .wav, .flac, .ogg, .m4a)")
            flt = Gtk.FileFilter()
            flt.set_name("Audio Files")
            for ext in AUDIO_EXTS:
                flt.add_pattern(f"*{ext}")
                flt.add_pattern(f"*{ext.upper()}")
            st_list = Gio.ListStore.new(Gtk.FileFilter)
            st_list.append(flt)
            fd.set_filters(st_list)

            def done(d: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
                try:
                    gf = d.open_finish(res)
                    if gf and gf.get_path():
                        p = os.path.realpath(gf.get_path())
                        state["audio"] = p
                        state["output"] = os.path.splitext(p)[0] + "_AI.mid"
                        in_lbl.set_text(os.path.basename(p))
                        out_lbl.set_text(os.path.basename(state["output"]))
                except GLib.Error:
                    pass

            fd.open(self, None, done)

        def on_pick_out(_b: Gtk.Button) -> None:
            fd = Gtk.FileDialog(title="Save Transcribed MIDI")
            if state["output"]:
                fd.set_initial_name(os.path.basename(state["output"]))

            def done(d: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
                try:
                    gf = d.save_finish(res)
                    if gf and gf.get_path():
                        p = gf.get_path()
                        if not p.lower().endswith((".mid", ".midi")):
                            p += ".mid"
                        state["output"] = p
                        out_lbl.set_text(os.path.basename(p))
                except GLib.Error:
                    pass

            fd.save(self, None, done)

        choose_in_btn.connect("clicked", on_pick_audio)
        choose_out_btn.connect("clicked", on_pick_out)

        # AI Mode dropdown + live description
        modes = [
            ("Full Song — Studio Mastering (De-Reverb + Dettato + MuScriptor 1.3B)", "studio_mastering"),
            ("Full Song — Studio Ultra (BS-RoFormer 6-Stem + Dettato v2)", "studio_ultra"),
            ("Full Song — MuScriptor 1.3B (Alternative Multi-Instrument)", "muscriptor_full"),
            ("Solo Piano — Studio Accuracy (Transkun v2)", "solo"),
            ("Solo Instrument — Guitar / Violin / Wind (MuScriptor 1.3B)", "muscriptor_solo"),
            ("Cover / Arrange to Instruments (YourMT3+)", "target"),
            ("Solo Piano Ensemble (Transkun + ByteDance)", "ensemble"),
            ("Legacy Full Song (HTDemucs + YourMT3+)", "multi"),
        ]
        mode_hints = {
            "studio_mastering": "Flagship mastering pipeline: De-Reverb + BS-RoFormer 6-Stem (or Mega 53-Stem) + Dettato v2 + MuScriptor 1.3B + Transkun v2 + CC10 Pan + Pitch Bend.",
            "studio_ultra": "High-speed full-song AI (BS-RoFormer 6-stem + Dettato v2 + Beat This!). No HF token needed.",
            "muscriptor_full": "Hybrid multi-instrument AI (YourMT3+ instrument recognition + MuScriptor 1.3B) for full songs.",
            "solo": "Studio-grade accuracy (~95%+) specifically for solo piano audio.",
            "muscriptor_solo": "Best for isolated single-instrument recordings (guitar, violin, flute, bass, vocals).",
            "target": "Extract or re-arrange a song onto selected target instruments.",
            "ensemble": "Dual-model voting (Transkun + ByteDance) for challenging solo piano passages.",
            "multi": "Alternative HTDemucs + YourMT3+ multi-instrument pipeline.",
        }
        mode_lbl = Gtk.Label(label="AI MODEL PIPELINE")
        mode_lbl.add_css_class("gv-section-label")
        mode_lbl.set_halign(Gtk.Align.START)
        box.append(mode_lbl)
        mode_dd = Gtk.DropDown.new_from_strings([m[0] for m in modes])
        box.append(mode_dd)

        mode_hint_lbl = Gtk.Label(label=mode_hints["studio_ultra"])
        mode_hint_lbl.add_css_class("dim-label")
        mode_hint_lbl.add_css_class("gv-song-meta")
        mode_hint_lbl.set_halign(Gtk.Align.START)
        mode_hint_lbl.set_xalign(0.0)
        mode_hint_lbl.set_wrap(True)
        mode_hint_lbl.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        box.append(mode_hint_lbl)

        # Solo instrument filter row (visible on main surface only when 'muscriptor_solo' is chosen)
        solo_inst_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        solo_inst_row.set_visible(False)
        solo_inst_lbl = Gtk.Label(label="Solo Instrument")
        solo_inst_lbl.add_css_class("gv-slider-label")
        solo_inst_lbl.set_halign(Gtk.Align.START)
        solo_inst_specs = [
            ("Auto-Detect Solo Instrument", "auto"),
            ("Acoustic Guitar", "acoustic_guitar"),
            ("Electric Guitar (Clean)", "clean_guitar"),
            ("Electric Guitar (Distorted)", "distorted_guitar"),
            ("Violin", "violin"),
            ("Cello", "cello"),
            ("Strings & Ensemble", "strings"),
            ("Saxophone / Reeds", "reeds"),
            ("Flute / Woodwinds", "winds"),
            ("Trumpet / Brass", "brass"),
            ("Electric Bass", "bass"),
            ("Electric Piano (Rhodes / FM)", "electric_piano"),
            ("Synth Lead (V-Pop / EDM)", "synth_lead"),
            ("Synth Pad (Atmosphere)", "synth_pad"),
            ("Synth Bass (808)", "synth_bass"),
            ("Đàn Tranh (Zither)", "dan_tranh"),
            ("Sáo Trúc (Bamboo Flute)", "sao_truc"),
            ("Đàn Nhị (Fiddle)", "dan_nhi"),
            ("Đàn Nguyệt / Tỳ Bà (Lute)", "dan_nguyet"),
            ("Đàn Bầu (Monochord)", "dan_bau"),
            ("Đàn Tam Thập Lục (Dulcimer)", "dan_tam_thap_luc"),
            ("Đàn T'rưng (Bamboo Xylophone)", "trung"),
            ("Lead Vocals", "vocals"),
            ("Drum Kit", "drums"),
        ]
        solo_inst_dd = Gtk.DropDown.new_from_strings([s[0] for s in solo_inst_specs])
        solo_inst_dd.set_hexpand(True)
        solo_inst_row.append(solo_inst_lbl)
        solo_inst_row.append(solo_inst_dd)
        box.append(solo_inst_row)

        # Hugging Face token UX: compact ready bar when saved, setup box only when needed or requested
        def _check_hf_token_ready() -> bool:
            if os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip():
                return True
            tok_file = os.path.expanduser("~/.cache/huggingface/token")
            try:
                return os.path.isfile(tok_file) and bool(open(tok_file, encoding="utf-8").read().strip())
            except OSError:
                return False

        hf_edit_state = {"expanded": False}

        hf_ready_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        hf_ready_badge = Gtk.Label(label="✓ Hugging Face Ready")
        hf_ready_badge.add_css_class("gv-stat-pill")
        hf_ready_badge.add_css_class("gv-pedal-active")
        hf_ready_badge.set_halign(Gtk.Align.START)
        hf_ready_spacer = Gtk.Box()
        hf_ready_spacer.set_hexpand(True)
        hf_change_btn = Gtk.Button(label="Change Token")
        hf_change_btn.add_css_class("flat")
        hf_ready_row.append(hf_ready_badge)
        hf_ready_row.append(hf_ready_spacer)
        hf_ready_row.append(hf_change_btn)
        box.append(hf_ready_row)

        hf_setup_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        hf_setup_box.add_css_class("gv-track-card")

        hf_status_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        hf_badge = Gtk.Label(label="Gated 1.3B Model: Accept license on HF & save Read Token")
        hf_badge.add_css_class("gv-stat-pill")
        hf_badge.set_hexpand(True)
        hf_badge.set_halign(Gtk.Align.START)
        hf_badge.set_wrap(True)
        hf_badge.set_wrap_mode(Pango.WrapMode.WORD_CHAR)

        def _open_hf_page(_b: Gtk.Button) -> None:
            import webbrowser

            webbrowser.open("https://huggingface.co/MuScriptor/muscriptor-large")

        hf_open_btn = Gtk.Button(label="Accept License ↗")
        hf_open_btn.add_css_class("flat")
        hf_open_btn.set_tooltip_text("Open MuScriptor 1.3B Hugging Face model page to accept CC BY-NC 4.0 license")
        hf_open_btn.connect("clicked", _open_hf_page)
        hf_status_row.append(hf_badge)
        hf_status_row.append(hf_open_btn)
        hf_setup_box.append(hf_status_row)

        hf_tok_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        hf_entry = Gtk.PasswordEntry()
        hf_entry.set_property("placeholder-text", "hf_... (Hugging Face Read Token)")
        hf_entry.set_show_peek_icon(True)
        hf_entry.set_hexpand(True)
        hf_save_btn = Gtk.Button(label="Save Token")

        def _sync_hf_ui(is_muscriptor: bool = True) -> None:
            ready = _check_hf_token_ready()
            if ready:
                hf_badge.set_text("✓ Hugging Face Ready (CC BY-NC 4.0)")
                hf_badge.add_css_class("gv-pedal-active")
            else:
                hf_badge.set_text("Gated 1.3B Model: Accept license on HF & save Read Token")
                hf_badge.remove_css_class("gv-pedal-active")
            hf_ready_row.set_visible(is_muscriptor and ready)
            hf_setup_box.set_visible(is_muscriptor and ((not ready) or hf_edit_state["expanded"]))
            hf_change_btn.set_label("Hide Token" if hf_edit_state["expanded"] else "Change Token")

        def _on_toggle_hf_setup(_b: Gtk.Button) -> None:
            hf_edit_state["expanded"] = not hf_edit_state["expanded"]
            sel_m = modes[int(mode_dd.get_selected())][1]
            _sync_hf_ui(sel_m in ("muscriptor_full", "muscriptor_solo"))

        def _on_save_hf_token(_b: Gtk.Button) -> None:
            tok = hf_entry.get_text().strip()
            if not tok:
                self._toast("Paste your Hugging Face token first (starts with hf_)")
                return
            cache_dir = os.path.expanduser("~/.cache/huggingface")
            os.makedirs(cache_dir, exist_ok=True)
            tok_path = os.path.join(cache_dir, "token")
            with open(tok_path, "w", encoding="utf-8") as tf:
                tf.write(tok)
            if sys.platform != "win32":
                os.chmod(tok_path, 0o600)
            os.environ["HF_TOKEN"] = tok
            hf_entry.set_text("")
            hf_edit_state["expanded"] = False
            sel_m = modes[int(mode_dd.get_selected())][1]
            _sync_hf_ui(sel_m in ("muscriptor_full", "muscriptor_solo"))
            self._toast("Hugging Face token saved cleanly!")

        hf_change_btn.connect("clicked", _on_toggle_hf_setup)
        hf_save_btn.connect("clicked", _on_save_hf_token)
        hf_tok_row.append(hf_entry)
        hf_tok_row.append(hf_save_btn)
        hf_setup_box.append(hf_tok_row)
        box.append(hf_setup_box)

        # Collapsible Advanced Settings holding expert options with clean aligned non-truncating labels
        adv_expander = Gtk.Expander(label="Advanced Settings")
        adv_expander.set_expanded(False)

        adv_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        adv_box.add_css_class("gv-track-card")
        adv_box.set_margin_top(6)

        adv_lbl_group = Gtk.SizeGroup(mode=Gtk.SizeGroupMode.HORIZONTAL)

        def _make_adv_row(label_text: str, widget: Gtk.Widget, tooltip: Optional[str] = None) -> Gtk.Box:
            row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
            lbl = Gtk.Label(label=label_text)
            lbl.add_css_class("gv-slider-label")
            lbl.set_halign(Gtk.Align.START)
            adv_lbl_group.add_widget(lbl)
            if tooltip:
                row.set_tooltip_text(tooltip)
            if isinstance(widget, Gtk.Switch):
                spacer = Gtk.Box()
                spacer.set_hexpand(True)
                widget.set_halign(Gtk.Align.END)
                row.append(lbl)
                row.append(spacer)
                row.append(widget)
            else:
                widget.set_hexpand(True)
                row.append(lbl)
                row.append(widget)
            adv_box.append(row)
            return row

        mus_sizes = [
            ("Large (1.3B)", "large"),
            ("Medium (300M)", "medium"),
            ("Small (100M)", "small"),
        ]
        mus_size_dd = Gtk.DropDown.new_from_strings([s[0] for s in mus_sizes])
        mus_size_row = _make_adv_row("Model Size", mus_size_dd)

        mus_quants = [
            ("Auto (Recommended)", "auto"),
            ("FP16 (~3.4 GB)", "fp16"),
            ("INT8 (~2.1 GB)", "int8"),
            ("INT4 (~1.5 GB)", "int4"),
        ]
        mus_quant_dd = Gtk.DropDown.new_from_strings([q[0] for q in mus_quants])
        mus_quant_row = _make_adv_row("Precision", mus_quant_dd)

        mus_stems = [
            ("Direct Mix (Recommended)", "off"),
            ("Remove Lead Vocals (HTDemucs)", "vocal-clean"),
            ("6-Stem Split (Experimental)", "6stem"),
        ]
        mus_stem_dd = Gtk.DropDown.new_from_strings([s[0] for s in mus_stems])
        mus_stem_row = _make_adv_row("Audio Input", mus_stem_dd)

        mus_styles = [
            ("Auto (Natural)", "auto"),
            ("Pop / V-Pop / Synth", "vpop"),
            ("EDM / Synthwave", "edm"),
            ("Anime OST / J-Rock", "anime"),
            ("Rock / Metal", "rock"),
            ("Orchestra / Classical", "orchestra"),
            ("Jazz / Lo-Fi / R&B", "jazz"),
            ("Acoustic / Ballad", "acoustic"),
            ("Vietnamese Folk-Pop", "vietnamese"),
            ("East-Asian Traditional", "east_asian"),
            ("Chiptune / 8-Bit", "chiptune"),
        ]
        mus_style_dd = Gtk.DropDown.new_from_strings([s[0] for s in mus_styles])
        mus_style_row = _make_adv_row("Genre Palette", mus_style_dd)

        mix_prof_dd = Gtk.DropDown.new_from_strings([m[0] for m in MIX_PROFILE_LABELS])
        mix_prof_row = _make_adv_row(
            "Instrument Mix",
            mix_prof_dd,
            tooltip="Target mix balance across Guitar, Piano, Lead, Bass, Drums, and Strings/Pads",
        )

        mus_speeds = [
            ("Accurate (Best Notes)", "accurate"),
            ("Fast (~3× Faster)", "fast"),
        ]
        mus_speed_dd = Gtk.DropDown.new_from_strings([s[0] for s in mus_speeds])
        mus_speed_row = _make_adv_row("Decoding", mus_speed_dd)

        mus_recovers = [
            ("Smart Hybrid Guide (Recommended)", "auto"),
            ("Off (Single Pass)", "off"),
        ]
        mus_recover_dd = Gtk.DropDown.new_from_strings([r[0] for r in mus_recovers])
        mus_recover_row = _make_adv_row("Missed Notes", mus_recover_dd)

        mus_play_sw = Gtk.Switch(active=True)
        mus_play_row = _make_adv_row(
            "Playability",
            mus_play_sw,
            tooltip="Clamp Bass E1–G4, cap Guitar chords to 3–4 notes, smooth String legato",
        )

        ultra_voc_modes = [
            ("Rescue Solo Leads Only (Recommended)", "leads-only"),
            ("Include Lead Vocals + Solos", "full"),
            ("Off (Pure Accompaniment)", "off"),
        ]
        ultra_voc_dd = Gtk.DropDown.new_from_strings([v[0] for v in ultra_voc_modes])
        ultra_voc_row = _make_adv_row(
            "Lead Vocals",
            ultra_voc_dd,
            tooltip="Rescue sax/violin/synth solos leaked into vocals stem, include full singing vocals, or exclude vocals",
        )

        ultra_drum_kits = [
            ("Auto (Match Song Style)", "auto"),
            ("Standard Kit", "standard"),
            ("Room Kit", "room"),
            ("Power / Rock Kit", "power"),
            ("Electronic Kit", "electronic"),
            ("TR-808 / 909 Kit", "808"),
            ("Jazz Kit", "jazz"),
            ("Brush Kit", "brush"),
            ("Orchestra Kit", "orchestra"),
        ]
        ultra_drum_dd = Gtk.DropDown.new_from_strings([d[0] for d in ultra_drum_kits])
        ultra_drum_row = _make_adv_row(
            "Drum Kit",
            ultra_drum_dd,
            tooltip="GM/GS Drum Kit preset on Channel 9 (or Auto based on song style)",
        )

        ultra_sep_modes = [
            ("BS-RoFormer 6-Stem (Fast Default)", "auto"),
            ("Mega 53-Stem (Max Instruments on `other`)", "mega_53"),
            ("HTDemucs 6-Stem (Fallback)", "htdemucs"),
            ("Off (Zero Separator)", "off"),
        ]
        ultra_sep_dd = Gtk.DropDown.new_from_strings([s[0] for s in ultra_sep_modes])
        ultra_sep_row = _make_adv_row(
            "Separator",
            ultra_sep_dd,
            tooltip="BS-RoFormer 6-stem or Mega 53-stem CPU-accumulated separation on `other` for sax/violin/brass/flute isolation",
        )

        ultra_derev_modes = [
            ("Auto (Clean Wet Reverb Tail)", "auto"),
            ("Force De-Reverb On", "on"),
            ("Off (Dry Original)", "off"),
        ]
        ultra_derev_dd = Gtk.DropDown.new_from_strings([r[0] for r in ultra_derev_modes])
        ultra_derev_row = _make_adv_row(
            "De-Reverb",
            ultra_derev_dd,
            tooltip="Neural BS-RoFormer De-Reverb before stem separation to sharpen reverb-blurred note offsets",
        )

        ultra_pb_sw = Gtk.Switch(active=True)
        ultra_pb_row = _make_adv_row(
            "Pitch Bend",
            ultra_pb_sw,
            tooltip="Continuous 0xE0 vibrato & slide pitch-bend extraction via torchfcpe on expressive solo leads",
        )

        hw_modes = [
            ("Auto (Recommended)", "auto"),
            ("NVIDIA / AMD GPU", "cuda"),
            ("Integrated GPU", "igpu"),
            ("CPU Only", "cpu"),
        ]
        hw_dd = Gtk.DropDown.new_from_strings([h[0] for h in hw_modes])
        _make_adv_row("Hardware", hw_dd)

        clean_modes = [("Balanced", "balanced"), ("Strict (Extra Clean)", "strict"), ("Raw / Detailed", "off")]
        clean_dd = Gtk.DropDown.new_from_strings([c[0] for c in clean_modes])
        _make_adv_row("Cleanup", clean_dd)

        split_sw = Gtk.Switch(active=True)
        _make_adv_row("Split Piano L/R", split_sw)

        adv_expander.set_child(adv_box)

        # Target Instrument Set List panel (visible when 'target' mode is chosen; Auto-Detect ON by default)
        target_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        target_box.set_visible(False)

        auto_inst_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        auto_inst_lbl = Gtk.Label(label="Auto-Detect Instruments in Song (recommended if unsure)")
        auto_inst_lbl.add_css_class("gv-slider-label")
        auto_inst_lbl.set_hexpand(True)
        auto_inst_lbl.set_halign(Gtk.Align.START)
        auto_inst_lbl.set_wrap(True)
        auto_inst_sw = Gtk.Switch(active=True)
        auto_inst_row.append(auto_inst_lbl)
        auto_inst_row.append(auto_inst_sw)
        target_box.append(auto_inst_row)

        t_hdr = Gtk.Label(label="TARGET INSTRUMENTS: AUTO-DETECT (DETECTS ALL INSTRUMENTS IN SONG)")
        t_hdr.add_css_class("gv-section-label")
        t_hdr.set_halign(Gtk.Align.START)
        target_box.append(t_hdr)

        preset_row = Gtk.FlowBox()
        preset_row.set_selection_mode(Gtk.SelectionMode.NONE)
        preset_row.set_column_spacing(4)
        preset_row.set_row_spacing(4)
        preset_row.set_max_children_per_line(7)

        target_items = [(spec.key, spec.short_label) for spec in TARGET_INSTRUMENTS]
        target_checks: Dict[str, Gtk.CheckButton] = {}
        t_grid = Gtk.Grid(row_spacing=4, column_spacing=8)
        for idx, (ikey, ilabel) in enumerate(target_items):
            cb = Gtk.CheckButton(label=ilabel)
            cb.set_active(ikey == "piano")
            target_checks[ikey] = cb
            t_grid.attach(cb, idx % 3, idx // 3, 1, 1)

        t_scroll = Gtk.ScrolledWindow()
        t_scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        t_scroll.set_propagate_natural_height(True)
        t_scroll.set_max_content_height(180)
        t_scroll.set_child(t_grid)

        def _apply_preset(keys: List[str]) -> None:
            auto_inst_sw.set_active(False)
            kset = set(keys)
            for k, cb in target_checks.items():
                cb.set_active(k in kset)

        auto_btn = Gtk.Button(label="Auto")
        auto_btn.set_tooltip_text("Automatically detect all instruments used in the song")
        auto_btn.connect("clicked", lambda _b: auto_inst_sw.set_active(True))
        preset_row.append(auto_btn)

        for p_lbl, p_keys in [
            ("Piano", INSTRUMENT_PRESETS["piano"]),
            ("Electronic", INSTRUMENT_PRESETS["electronic"]),
            ("Band", INSTRUMENT_PRESETS["band"]),
            ("Orchestra", INSTRUMENT_PRESETS["orchestra"]),
            ("Folk / World", INSTRUMENT_PRESETS["folk_world"]),
            ("All", INSTRUMENT_PRESETS["all"]),
        ]:
            pb = Gtk.Button(label=p_lbl)
            pb.connect("clicked", lambda _b, ks=p_keys: _apply_preset(ks))
            preset_row.append(pb)

        target_box.append(preset_row)
        target_box.append(t_scroll)

        arr_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        arr_lbl = Gtk.Label(label="Arrange full song cover onto chosen instrument(s) (off = extract original stem only)")
        arr_lbl.add_css_class("gv-slider-label")
        arr_lbl.set_hexpand(True)
        arr_lbl.set_halign(Gtk.Align.START)
        arr_lbl.set_wrap(True)
        arrange_sw = Gtk.Switch(active=True)
        arr_row.append(arr_lbl)
        arr_row.append(arrange_sw)
        target_box.append(arr_row)

        def _sync_target_auto_ui(*_args) -> None:
            is_auto = auto_inst_sw.get_active()
            t_grid.set_sensitive(not is_auto)
            arr_row.set_sensitive(not is_auto)
            t_hdr.set_text(
                "TARGET INSTRUMENTS: AUTO-DETECT (DETECTS ALL INSTRUMENTS IN SONG)"
                if is_auto
                else "TARGET INSTRUMENT SET LIST (CUSTOM / COVER)"
            )

        auto_inst_sw.connect("notify::active", _sync_target_auto_ui)
        _sync_target_auto_ui()

        box.append(target_box)

        def _on_mode_changed(*_args) -> None:
            sel_mode = modes[int(mode_dd.get_selected())][1]
            sel_stem = mus_stems[int(mus_stem_dd.get_selected())][1]
            is_mus = sel_mode in ("muscriptor_full", "muscriptor_solo")
            is_ultra = sel_mode in ("studio_mastering", "studio_ultra")
            mode_hint_lbl.set_text(mode_hints.get(sel_mode, ""))
            target_box.set_visible(sel_mode == "target")
            solo_inst_row.set_visible(sel_mode == "muscriptor_solo")
            _sync_hf_ui(is_mus)
            mus_size_row.set_visible(is_mus)
            mus_quant_row.set_visible(is_mus)
            mus_speed_row.set_visible(is_mus)
            mus_stem_row.set_visible(sel_mode == "muscriptor_full")
            mus_recover_row.set_visible(sel_mode == "muscriptor_full" and sel_stem != "6stem")
            mus_style_row.set_visible(is_ultra or sel_mode == "muscriptor_full")
            mix_prof_row.set_visible(is_ultra or sel_mode == "muscriptor_full")
            mus_play_row.set_visible(is_ultra or sel_mode == "muscriptor_full")
            ultra_voc_row.set_visible(is_ultra)
            ultra_drum_row.set_visible(is_ultra)
            ultra_sep_row.set_visible(is_ultra)
            ultra_derev_row.set_visible(is_ultra)
            ultra_pb_row.set_visible(is_ultra)
            ultra_pb_sw.set_active(sel_mode == "studio_mastering")

        mode_dd.connect("notify::selected", _on_mode_changed)
        mus_stem_dd.connect("notify::selected", _on_mode_changed)
        _on_mode_changed()

        also_sheet_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        also_sheet_lbl = Gtk.Label(label="Also generate Sheet Music / Guitar TAB PDF")
        also_sheet_lbl.add_css_class("gv-slider-label")
        also_sheet_lbl.set_hexpand(True)
        also_sheet_lbl.set_halign(Gtk.Align.START)
        also_sheet_sw = Gtk.Switch(active=False)
        also_sheet_row.append(also_sheet_lbl)
        also_sheet_row.append(also_sheet_sw)
        box.append(also_sheet_row)
        box.append(adv_expander)

        footer_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        footer_box.set_margin_top(10)
        footer_box.set_margin_bottom(16)
        footer_box.set_margin_start(18)
        footer_box.set_margin_end(18)

        stage_lbl = Gtk.Label(label="Ready (Auto Hardware)")
        stage_lbl.add_css_class("gv-song-meta")
        stage_lbl.set_halign(Gtk.Align.START)
        stage_lbl.set_xalign(0.0)
        stage_lbl.set_wrap(True)
        stage_lbl.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        stage_lbl.set_max_width_chars(64)
        stage_lbl.set_visible(False)
        footer_box.append(stage_lbl)

        prog_bar = Gtk.ProgressBar()
        prog_bar.set_show_text(True)
        prog_bar.set_visible(False)
        footer_box.append(prog_bar)

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        btn_row.set_halign(Gtk.Align.END)
        cancel_btn = Gtk.Button(label="Cancel")
        run_btn = Gtk.Button(label="Transcribe Audio")
        run_btn.add_css_class("suggested-action")
        btn_row.append(cancel_btn)
        btn_row.append(run_btn)
        footer_box.append(btn_row)
        outer_box.append(footer_box)

        def on_cancel(_b: Gtk.Button) -> None:
            p = proc_holder["proc"]
            if p is not None and p.poll() is None:
                p.terminate()
            dlg.close()

        def on_run(_b: Gtk.Button) -> None:
            audio_p = state["audio"]
            if not audio_p or not os.path.isfile(audio_p):
                self._toast("Please choose an audio file first")
                return
            out_p = state["output"] or (os.path.splitext(audio_p)[0] + "_AI.mid")
            mode_val = modes[int(mode_dd.get_selected())][1]
            clean_val = clean_modes[int(clean_dd.get_selected())][1]
            hw_val = hw_modes[int(hw_dd.get_selected())][1]

            if mode_val in ("studio_mastering", "studio_ultra"):
                cur_mus_py = resolve_muscriptor_python()
                if not cur_mus_py:
                    dlg.close()
                    dlg_need = Adw.AlertDialog(
                        heading="Studio Mastering / Ultra AI Runtime Not Installed",
                        body="Install 'Studio Ultra + MuScriptor 1.3B Multi-Instrument AI Engine' in Setup Manager to use this pipeline.",
                    )
                    dlg_need.add_response("cancel", "Cancel")
                    dlg_need.add_response("install", "Open Setup Manager")
                    dlg_need.set_response_appearance("install", Adw.ResponseAppearance.SUGGESTED)
                    dlg_need.connect(
                        "response",
                        lambda _d, r: self._open_assets_manager_dialog() if r == "install" else None,
                    )
                    dlg_need.present(self)
                    return
                mus_style = mus_styles[int(mus_style_dd.get_selected())][1]
                mix_prof = MIX_PROFILE_LABELS[int(mix_prof_dd.get_selected())][1]
                mus_play = "on" if mus_play_sw.get_active() else "off"
                voc_mode = ultra_voc_modes[int(ultra_voc_dd.get_selected())][1]
                drum_kit_val = ultra_drum_kits[int(ultra_drum_dd.get_selected())][1]
                sep_val = ultra_sep_modes[int(ultra_sep_dd.get_selected())][1]
                derev_val = ultra_derev_modes[int(ultra_derev_dd.get_selected())][1]
                pb_val = "on" if ultra_pb_sw.get_active() else "off"
                quality_val = "mastering" if mode_val == "studio_mastering" else "ultra"
                cmd = [
                    cur_mus_py,
                    STUDIO_HYBRID_WORKER,
                    audio_p,
                    out_p,
                    "--quality",
                    quality_val,
                    "--separator",
                    sep_val,
                    "--dereverb",
                    derev_val,
                    "--pitch-bend",
                    pb_val,
                    "--style",
                    mus_style,
                    "--mix-profile",
                    mix_prof,
                    "--playability",
                    mus_play,
                    "--vocals-mode",
                    voc_mode,
                    "--drum-kit",
                    drum_kit_val,
                    "--clean",
                    clean_val,
                    "--device",
                    hw_val,
                    "--json-progress",
                ]
                cur_ai_for_stem = resolve_ai_python()
                if cur_ai_for_stem:
                    cmd.extend(["--ai-python", cur_ai_for_stem])
            elif mode_val in ("muscriptor_full", "muscriptor_solo"):
                cur_mus_py = resolve_muscriptor_python()
                if not cur_mus_py:
                    dlg.close()
                    dlg_need = Adw.AlertDialog(
                        heading="MuScriptor 1.3B Runtime Not Installed",
                        body="Install 'MuScriptor 1.3B Next-Gen Multi-Instrument Engine' in Setup Manager to use this pipeline.",
                    )
                    dlg_need.add_response("cancel", "Cancel")
                    dlg_need.add_response("install", "Open Setup Manager")
                    dlg_need.set_response_appearance("install", Adw.ResponseAppearance.SUGGESTED)
                    dlg_need.connect(
                        "response",
                        lambda _d, r: self._open_assets_manager_dialog() if r == "install" else None,
                    )
                    dlg_need.present(self)
                    return
                mus_model = mus_sizes[int(mus_size_dd.get_selected())][1]
                mus_quant = mus_quants[int(mus_quant_dd.get_selected())][1]
                mus_stem = mus_stems[int(mus_stem_dd.get_selected())][1]
                mus_style = mus_styles[int(mus_style_dd.get_selected())][1]
                mix_prof = MIX_PROFILE_LABELS[int(mix_prof_dd.get_selected())][1]
                mus_recover = mus_recovers[int(mus_recover_dd.get_selected())][1]
                mus_speed = mus_speeds[int(mus_speed_dd.get_selected())][1]
                mus_play = "on" if mus_play_sw.get_active() else "off"
                solo_inst = solo_inst_specs[int(solo_inst_dd.get_selected())][1]
                cmd = [
                    cur_mus_py,
                    MUSCRIPTOR_WORKER,
                    audio_p,
                    out_p,
                    "--model",
                    mus_model,
                    "--quant",
                    mus_quant,
                    "--stem-split",
                    mus_stem,
                    "--style",
                    mus_style,
                    "--mix-profile",
                    mix_prof,
                    "--playability",
                    mus_play,
                    "--recover",
                    mus_recover,
                    "--speed",
                    mus_speed,
                    "--mode",
                    "full" if mode_val == "muscriptor_full" else "solo-instrument",
                    "--instrument",
                    solo_inst,
                    "--clean",
                    clean_val,
                    "--device",
                    hw_val,
                    "--json-progress",
                ]
                cur_ai_for_stem = resolve_ai_python()
                if cur_ai_for_stem:
                    cmd.extend(["--ai-python", cur_ai_for_stem])
                typed_tok = hf_entry.get_text().strip()
                if typed_tok:
                    cmd.extend(["--hf-token", typed_tok])
            else:
                cur_ai_py = resolve_ai_python()
                if not cur_ai_py:
                    dlg.close()
                    dlg_need = Adw.AlertDialog(
                        heading="AI Audio-to-MIDI Engine Not Installed",
                        body="Install 'AI Audio-to-MIDI Engine' in Setup Manager to run Transkun / ByteDance / YourMT3+ pipelines.",
                    )
                    dlg_need.add_response("cancel", "Cancel")
                    dlg_need.add_response("install", "Open Setup Manager")
                    dlg_need.set_response_appearance("install", Adw.ResponseAppearance.SUGGESTED)
                    dlg_need.connect(
                        "response",
                        lambda _d, r: self._open_assets_manager_dialog() if r == "install" else None,
                    )
                    dlg_need.present(self)
                    return
                cmd = [
                    cur_ai_py,
                    AI_WORKER,
                    audio_p,
                    out_p,
                    "--mode",
                    mode_val,
                    "--clean",
                    clean_val,
                    "--device",
                    hw_val,
                    "--json-progress",
                ]
            if split_sw.get_active():
                cmd.append("--split-hands")
            else:
                cmd.append("--no-split-hands")
            if mode_val == "target":
                if auto_inst_sw.get_active():
                    cmd.extend(["--instruments", "auto"])
                else:
                    chosen_insts = [k for k, cb in target_checks.items() if cb.get_active()] or ["piano"]
                    cmd.extend(["--instruments", ",".join(chosen_insts)])
                    if arrange_sw.get_active():
                        cmd.append("--arrange")
                    else:
                        cmd.append("--no-arrange")

            run_btn.set_sensitive(False)
            choose_in_btn.set_sensitive(False)
            choose_out_btn.set_sensitive(False)
            mode_dd.set_sensitive(False)
            hw_dd.set_sensitive(False)
            clean_dd.set_sensitive(False)
            split_sw.set_sensitive(False)
            mus_size_dd.set_sensitive(False)
            mus_quant_dd.set_sensitive(False)
            mus_stem_dd.set_sensitive(False)
            mus_style_dd.set_sensitive(False)
            mix_prof_dd.set_sensitive(False)
            mus_recover_dd.set_sensitive(False)
            mus_speed_dd.set_sensitive(False)
            mus_play_sw.set_sensitive(False)
            ultra_voc_dd.set_sensitive(False)
            ultra_drum_dd.set_sensitive(False)
            ultra_sep_dd.set_sensitive(False)
            ultra_derev_dd.set_sensitive(False)
            ultra_pb_sw.set_sensitive(False)
            solo_inst_dd.set_sensitive(False)
            stage_lbl.set_visible(True)
            prog_bar.set_visible(True)
            prog_bar.set_fraction(0.03)
            stage_lbl.set_text("Starting AI worker...")

            def worker() -> None:
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        bufsize=1,
                    )
                    proc_holder["proc"] = proc
                    final_summary = None
                    err_msg = None

                    if proc.stdout:
                        for line in proc.stdout:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                msg = json.loads(line)
                            except Exception:
                                continue
                            mtype = msg.get("type")
                            if mtype == "progress":
                                GLib.idle_add(prog_bar.set_fraction, float(msg.get("progress", 0.0)))
                                GLib.idle_add(stage_lbl.set_text, str(msg.get("stage", "")))
                            elif mtype == "done":
                                final_summary = msg
                            elif mtype == "error":
                                err_msg = msg.get("error", "Unknown transcription error")

                    rc = proc.wait()
                    if err_msg:
                        GLib.idle_add(on_fail, err_msg)
                    elif rc != 0:
                        stderr_txt = proc.stderr.read() if proc.stderr else ""
                        GLib.idle_add(on_fail, stderr_txt[-300:] or f"Worker exited with code {rc}")
                    elif final_summary:
                        GLib.idle_add(on_done, final_summary)
                except Exception as exc:
                    GLib.idle_add(on_fail, str(exc))

            def on_done(summary: dict) -> None:
                dlg.close()
                mid_path = summary["output_midi"]
                notes_n = summary.get("notes", 0)
                sec = summary.get("elapsed_sec", 0.0)
                dev = summary.get("device", "GPU")
                self.open_external_files([mid_path])
                if self._current_midi and len(self._current_midi.tracks) >= 2 and hasattr(self, "_inspector_stack"):
                    self._inspector_stack.set_visible_child_name("tracks")

                # Disable Force Piano automatically when opening a newly transcribed multi-instrument arrangement
                force_note = ""
                if self._force_piano and self._current_midi:
                    is_multi = (
                        mode_val in ("studio_mastering", "studio_ultra", "muscriptor_full", "multi")
                        or any(t.channel == 9 or t.program >= 2 for t in self._current_midi.tracks)
                    )
                    if is_multi:
                        self._force_piano = False
                        self._updating_ui = True
                        self._force_switch.set_active(False)
                        self._updating_ui = False
                        self._engine.set_force_piano(False)
                        self._reload_events_with_humanizer(preserve_pos=False)
                        self._rebuild_tracks_panel(self._current_midi)
                        self._save_settings()
                        force_note = " • Force Piano turned off for full-band playback"

                self._toast(f"AI Transcribed {notes_n} notes in {sec}s ({dev}){force_note}", timeout=6)
                if also_sheet_sw.get_active():
                    auto_layout = None
                    if mode_val == "muscriptor_solo":
                        s_inst = solo_inst_specs[int(solo_inst_dd.get_selected())][1]
                        if s_inst in ("acoustic_guitar", "clean_guitar", "distorted_guitar"):
                            auto_layout = "guitar-tab"
                        elif s_inst == "bass":
                            auto_layout = "bass-tab"
                    self._open_sheet_pdf_dialog(
                        midi_path=mid_path,
                        audio_path=audio_p,
                        auto_start=True,
                        default_layout=auto_layout,
                    )

            def on_fail(err: str) -> None:
                run_btn.set_sensitive(True)
                choose_in_btn.set_sensitive(True)
                choose_out_btn.set_sensitive(True)
                mode_dd.set_sensitive(True)
                hw_dd.set_sensitive(True)
                clean_dd.set_sensitive(True)
                split_sw.set_sensitive(True)
                mus_size_dd.set_sensitive(True)
                mus_quant_dd.set_sensitive(True)
                mus_stem_dd.set_sensitive(True)
                mus_style_dd.set_sensitive(True)
                mix_prof_dd.set_sensitive(True)
                mus_recover_dd.set_sensitive(True)
                mus_speed_dd.set_sensitive(True)
                mus_play_sw.set_sensitive(True)
                ultra_voc_dd.set_sensitive(True)
                ultra_drum_dd.set_sensitive(True)
                ultra_sep_dd.set_sensitive(True)
                ultra_derev_dd.set_sensitive(True)
                ultra_pb_sw.set_sensitive(True)
                solo_inst_dd.set_sensitive(True)
                stage_lbl.set_text(f"Error: {err}")
                self._toast(f"Transcription failed: {err}", timeout=6)

            threading.Thread(target=worker, daemon=True).start()

        cancel_btn.connect("clicked", on_cancel)
        run_btn.connect("clicked", on_run)
        dlg.set_child(outer_box)
        dlg.present(self)

    # ------------------------------------------------------------------ Human-Playable Sheet PDF & Guitar TAB
    def _open_sheet_pdf_dialog(
        self,
        midi_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        auto_start: bool = False,
        default_layout: Optional[str] = None,
    ) -> None:
        if not os.path.isfile(SHEET_WORKER):
            self._toast("Sheet Engraver worker not found")
            return
        if not resolve_ai_python():
            dlg_missing = Adw.AlertDialog(
                heading="Sheet Music Engraver Needs Setup",
                body="Click 'Open Setup Manager' to install LilyPond 2.24.4 & the Beat/Score runtime.",
            )
            dlg_missing.add_response("cancel", "Cancel")
            dlg_missing.add_response("install", "Open Setup Manager")
            dlg_missing.set_response_appearance("install", Adw.ResponseAppearance.SUGGESTED)
            dlg_missing.connect(
                "response",
                lambda _d, resp: self._open_assets_manager_dialog() if resp == "install" else None,
            )
            dlg_missing.present(self)
            return

        init_mid = midi_path or (self._current_midi.filepath if self._current_midi else None)
        dlg = Adw.Dialog(title="Engrave Sheet Music PDF & Guitar TAB")
        dlg.set_content_width(520)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        box.set_margin_top(18)
        box.set_margin_bottom(18)
        box.set_margin_start(18)
        box.set_margin_end(18)

        hdr = Gtk.Label(label="LilyPond 2.24.4 + Beat This! Neural Engraving & TAB")
        hdr.add_css_class("gv-song-title")
        hdr.set_halign(Gtk.Align.START)
        box.append(hdr)

        init_suffix = "_TAB.pdf" if default_layout in ("guitar-tab", "guitar-tab-only", "bass-tab") else "_Sheet.pdf"
        state: Dict[str, Optional[str]] = {
            "midi": init_mid,
            "audio": audio_path,
            "output": (os.path.splitext(init_mid)[0] + init_suffix) if init_mid else None,
        }
        proc_holder: Dict[str, Optional[subprocess.Popen]] = {"proc": None}

        in_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        in_lbl = Gtk.Label(label=os.path.basename(init_mid) if init_mid else "No MIDI file selected")
        in_lbl.add_css_class("gv-stat-pill")
        in_lbl.set_hexpand(True)
        in_lbl.set_halign(Gtk.Align.FILL)
        in_lbl.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        pick_mid_btn = Gtk.Button(label="Choose MIDI...")
        in_row.append(in_lbl)
        in_row.append(pick_mid_btn)
        box.append(in_row)

        out_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        out_lbl = Gtk.Label(
            label=os.path.basename(state["output"]) if state["output"] else "Output PDF: Auto (_Sheet.pdf)"
        )
        out_lbl.add_css_class("gv-song-meta")
        out_lbl.set_hexpand(True)
        out_lbl.set_halign(Gtk.Align.START)
        out_lbl.set_ellipsize(Pango.EllipsizeMode.MIDDLE)
        pick_out_btn = Gtk.Button(label="Save As...")
        out_row.append(out_lbl)
        out_row.append(pick_out_btn)
        box.append(out_row)

        def on_pick_mid(_b: Gtk.Button) -> None:
            fd = Gtk.FileDialog(title="Select MIDI File")
            flt = Gtk.FileFilter()
            flt.set_name("MIDI Files (*.mid, *.midi)")
            flt.add_pattern("*.mid")
            flt.add_pattern("*.midi")
            st_list = Gio.ListStore.new(Gtk.FileFilter)
            st_list.append(flt)
            fd.set_filters(st_list)

            def done(d: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
                try:
                    gf = d.open_finish(res)
                    if gf and gf.get_path():
                        p = os.path.realpath(gf.get_path())
                        state["midi"] = p
                        state["output"] = os.path.splitext(p)[0] + "_Sheet.pdf"
                        in_lbl.set_text(os.path.basename(p))
                        out_lbl.set_text(os.path.basename(state["output"]))
                except GLib.Error:
                    pass

            fd.open(self, None, done)

        def on_pick_out(_b: Gtk.Button) -> None:
            fd = Gtk.FileDialog(title="Save Sheet Music PDF")
            if state["output"]:
                fd.set_initial_name(os.path.basename(state["output"]))

            def done(d: Gtk.FileDialog, res: Gio.AsyncResult) -> None:
                try:
                    gf = d.save_finish(res)
                    if gf and gf.get_path():
                        p = gf.get_path()
                        if not p.lower().endswith(".pdf"):
                            p += ".pdf"
                        state["output"] = p
                        out_lbl.set_text(os.path.basename(p))
                except GLib.Error:
                    pass

            fd.save(self, None, done)

        pick_mid_btn.connect("clicked", on_pick_mid)
        pick_out_btn.connect("clicked", on_pick_out)

        diffs = [
            ("Playable Human Standard (Max 9th Span, 1/16)", "standard"),
            ("Easy / Sight-Reading (Max Octave, 1/8)", "easy"),
            ("Concert / Virtuoso Full Score", "virtuoso"),
        ]
        diff_dd = Gtk.DropDown.new_from_strings([d[0] for d in diffs])
        box.append(diff_dd)

        layouts = [
            ("Auto (Piano Grand Staff or Full Multi-Instrument)", "auto"),
            ("Guitar Notation + TAB (6-String Standard + Fretboard)", "guitar-tab"),
            ("Guitar TAB Only (6-String Fretboard)", "guitar-tab-only"),
            ("Bass Notation + TAB (4-String / 5-String)", "bass-tab"),
            ("Full Multi-Instrument Score + Guitar/Bass TAB", "full-score-tab"),
            ("2-Hand Playable Piano Arrangement", "piano-reduction"),
            ("Full Multi-Instrument Score (Standard Notation)", "full-score"),
        ]
        layout_dd = Gtk.DropDown.new_from_strings([l[0] for l in layouts])
        if default_layout:
            for l_idx, (_, l_val) in enumerate(layouts):
                if l_val == default_layout:
                    layout_dd.set_selected(l_idx)
                    break
        box.append(layout_dd)

        tunings = [
            ("Auto (Standard Guitar / 4-Str Bass)", "auto"),
            ("Standard Guitar (E A D G B e)", "standard"),
            ("Drop D Guitar (D A D G B e)", "drop_d"),
            ("Eb / Half-Step Down (Eb Ab Db Gb Bb eb)", "eb_standard"),
            ("D Standard Guitar (D G C F A d)", "d_standard"),
            ("DADGAD Acoustic (D A D G A d)", "dadgad"),
            ("Open G Guitar (D G D G B d)", "open_g"),
            ("Standard 4-String Bass (E A D G)", "bass_standard"),
            ("Drop D 4-String Bass (D A D G)", "bass_drop_d"),
            ("5-String Bass (B E A D G)", "bass_5"),
        ]
        tuning_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        tuning_lbl = Gtk.Label(label="Tuning")
        tuning_lbl.add_css_class("gv-slider-label")
        tuning_lbl.set_halign(Gtk.Align.START)
        tuning_dd = Gtk.DropDown.new_from_strings([t[0] for t in tunings])
        tuning_dd.set_hexpand(True)
        tuning_row.append(tuning_lbl)
        tuning_row.append(tuning_dd)
        box.append(tuning_row)

        def make_toggle(label_txt: str, default_val: bool) -> Tuple[Gtk.Box, Gtk.Switch]:
            r = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            lbl = Gtk.Label(label=label_txt)
            lbl.add_css_class("gv-slider-label")
            lbl.set_hexpand(True)
            lbl.set_halign(Gtk.Align.START)
            sw = Gtk.Switch(active=default_val)
            r.append(lbl)
            r.append(sw)
            box.append(r)
            return r, sw

        _gpu_row, gpu_beats_sw = make_toggle("Beat This! Neural Barline Alignment (Auto GPU/CPU)", True)
        _chords_row, chords_sw = make_toggle("Chord Symbols Above Staff (Cmaj7, Am...)", True)
        pedals_row, pedals_sw = make_toggle("Sustain Pedal Markings (Ped. / *)", True)
        fing_row, fing_sw = make_toggle("Piano Fingering Numbers (1–5)", False)
        ascii_row, ascii_tab_sw = make_toggle("Also Save Plain-Text ASCII TAB (.txt)", True)
        _xml_row, xml_sw = make_toggle("Also Save Editable MusicXML (.musicxml)", False)

        def _sync_sheet_layout_ui(*_args: object) -> None:
            sel_l = layouts[int(layout_dd.get_selected())][1]
            is_tab = sel_l in ("guitar-tab", "guitar-tab-only", "bass-tab", "full-score-tab")
            is_pure_tab = sel_l in ("guitar-tab", "guitar-tab-only", "bass-tab")
            tuning_row.set_visible(is_tab)
            ascii_row.set_visible(is_tab)
            pedals_row.set_visible(not is_pure_tab)
            fing_row.set_visible(not is_pure_tab)

        layout_dd.connect("notify::selected", _sync_sheet_layout_ui)
        _sync_sheet_layout_ui()

        stage_lbl = Gtk.Label(label="Ready")
        stage_lbl.add_css_class("gv-song-meta")
        stage_lbl.set_halign(Gtk.Align.START)
        stage_lbl.set_xalign(0.0)
        stage_lbl.set_wrap(True)
        stage_lbl.set_wrap_mode(Pango.WrapMode.WORD_CHAR)
        stage_lbl.set_max_width_chars(64)
        stage_lbl.set_visible(False)
        box.append(stage_lbl)

        prog_bar = Gtk.ProgressBar()
        prog_bar.set_show_text(True)
        prog_bar.set_visible(False)
        box.append(prog_bar)

        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        btn_row.set_halign(Gtk.Align.END)
        cancel_btn = Gtk.Button(label="Cancel")
        run_btn = Gtk.Button(label="Generate Sheet PDF")
        run_btn.add_css_class("suggested-action")
        btn_row.append(cancel_btn)
        btn_row.append(run_btn)
        box.append(btn_row)

        def on_cancel(_b: Gtk.Button) -> None:
            p = proc_holder["proc"]
            if p is not None and p.poll() is None:
                p.terminate()
            dlg.close()

        def on_run(_b: Optional[Gtk.Button] = None) -> None:
            mid_p = state["midi"]
            if not mid_p or not os.path.isfile(mid_p):
                self._toast("Please select or load a MIDI file first")
                return
            sel_layout = layouts[int(layout_dd.get_selected())][1]
            sel_tuning = tunings[int(tuning_dd.get_selected())][1]
            default_suf = "_TAB.pdf" if sel_layout in ("guitar-tab", "guitar-tab-only", "bass-tab") else "_Sheet.pdf"
            out_p = state["output"] or (os.path.splitext(mid_p)[0] + default_suf)
            cmd = [
                _get_ai_python(),
                SHEET_WORKER,
                mid_p,
                out_p,
                "--difficulty",
                diffs[int(diff_dd.get_selected())][1],
                "--layout",
                sel_layout,
                "--tuning",
                sel_tuning,
                "--gpu-beats" if gpu_beats_sw.get_active() else "--no-gpu-beats",
                "--chords" if chords_sw.get_active() else "--no-chords",
                "--pedals" if pedals_sw.get_active() else "--no-pedals",
                "--fingerings" if fing_sw.get_active() else "--no-fingerings",
                "--device",
                "auto",
                "--json-progress",
            ]
            if state["audio"] and os.path.isfile(state["audio"]):
                cmd.extend(["--audio", state["audio"]])
            if xml_sw.get_active():
                cmd.append("--musicxml")
            if ascii_row.get_visible() and ascii_tab_sw.get_active():
                cmd.append("--ascii-tab")

            run_btn.set_sensitive(False)
            pick_mid_btn.set_sensitive(False)
            pick_out_btn.set_sensitive(False)
            diff_dd.set_sensitive(False)
            layout_dd.set_sensitive(False)
            tuning_dd.set_sensitive(False)
            ascii_tab_sw.set_sensitive(False)
            stage_lbl.set_visible(True)
            prog_bar.set_visible(True)
            prog_bar.set_fraction(0.05)
            stage_lbl.set_text("Preparing sheet / guitar TAB engraving...")

            def worker() -> None:
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        bufsize=1,
                    )
                    proc_holder["proc"] = proc
                    final_summary = None
                    err_msg = None

                    if proc.stdout:
                        for line in proc.stdout:
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                msg = json.loads(line)
                            except Exception:
                                continue
                            mtype = msg.get("type")
                            if mtype == "progress":
                                GLib.idle_add(prog_bar.set_fraction, float(msg.get("progress", 0.0)))
                                GLib.idle_add(stage_lbl.set_text, str(msg.get("stage", "")))
                            elif mtype == "done":
                                final_summary = msg
                            elif mtype == "error":
                                err_msg = msg.get("error", "Unknown engraving error")

                    rc = proc.wait()
                    if err_msg:
                        GLib.idle_add(on_fail, err_msg)
                    elif rc != 0:
                        st_err = proc.stderr.read() if proc.stderr else ""
                        GLib.idle_add(on_fail, st_err[-300:] or f"Engraver exited with code {rc}")
                    elif final_summary:
                        GLib.idle_add(on_done, final_summary)
                except Exception as exc:
                    GLib.idle_add(on_fail, str(exc))

            def on_done(summary: dict) -> None:
                dlg.close()
                pdf_p = summary["output_pdf"]
                bars = summary.get("bars", 0)
                key_s = summary.get("key", "")
                sec = summary.get("elapsed_sec", 0.0)
                kind_lbl = "Guitar TAB PDF" if summary.get("tuning") else "Sheet PDF"
                toast = Adw.Toast.new(f"{kind_lbl} ready ({bars} bars, {key_s}) in {sec}s")
                toast.set_timeout(8)
                toast.set_button_label("Open PDF")
                toast.connect("button-clicked", lambda _t: subprocess.Popen(["xdg-open", pdf_p]))
                self._toast_overlay.add_toast(toast)

            def on_fail(err: str) -> None:
                run_btn.set_sensitive(True)
                pick_mid_btn.set_sensitive(True)
                pick_out_btn.set_sensitive(True)
                diff_dd.set_sensitive(True)
                layout_dd.set_sensitive(True)
                tuning_dd.set_sensitive(True)
                ascii_tab_sw.set_sensitive(True)
                stage_lbl.set_text(f"Error: {err}")
                self._toast(f"Sheet PDF failed: {err}", timeout=6)

            threading.Thread(target=worker, daemon=True).start()

        cancel_btn.connect("clicked", on_cancel)
        run_btn.connect("clicked", on_run)
        dlg.set_child(box)
        dlg.present(self)
        if auto_start and init_mid:
            GLib.idle_add(on_run)

    # ------------------------------------------------------------------ Shortcuts & Tick
    def _setup_shortcuts(self) -> None:
        ctrl = Gtk.EventControllerKey()
        ctrl.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        ctrl.connect("key-pressed", self._on_key_pressed)
        self.add_controller(ctrl)

    def _on_key_pressed(
        self, _ctrl: Gtk.EventControllerKey, keyval: int, _keycode: int, _state: Gdk.ModifierType
    ) -> bool:
        focus = self.get_focus()
        if isinstance(focus, Gtk.Text):
            return False

        if keyval == Gdk.KEY_space:
            self._toggle_play_pause()
            return True
        if keyval == Gdk.KEY_Left:
            st = self._engine.poll_state()
            self._engine.seek(max(0.0, st.current_time - 5.0))
            return True
        if keyval == Gdk.KEY_Right:
            st = self._engine.poll_state()
            dur = self._current_midi.duration_sec if self._current_midi else st.duration
            self._engine.seek(min(dur, st.current_time + 5.0))
            return True
        if keyval == Gdk.KEY_Up:
            self._vol_scale.set_value(min(1.25, self._dsp_cfg.volume + 0.05))
            return True
        if keyval == Gdk.KEY_Down:
            self._vol_scale.set_value(max(0.0, self._dsp_cfg.volume - 0.05))
            return True
        if keyval in (Gdk.KEY_n, Gdk.KEY_N):
            self._play_next()
            return True
        if keyval in (Gdk.KEY_p, Gdk.KEY_P):
            self._play_prev()
            return True
        if keyval in (Gdk.KEY_l, Gdk.KEY_L):
            self._loop_btn.set_active(not self._loop_btn.get_active())
            return True
        if keyval == Gdk.KEY_Escape:
            self._stop_playback()
            return True
        return False

    def _on_ui_tick(self) -> bool:
        st = self._engine.poll_state()

        is_play = bool(st.is_playing)
        target_icon = "media-playback-pause-symbolic" if is_play else "media-playback-start-symbolic"
        if self._play_btn.get_icon_name() != target_icon:
            self._play_btn.set_icon_name(target_icon)

        self._elapsed_lbl.set_text(fmt_time(st.current_time))
        self._updating_ui = True
        self._scrubber.set_value(st.current_time)
        self._updating_ui = False

        self._voices_pill.set_text(f"Voices: {st.active_voices} / 512")
        if st.sustain_down:
            self._pedal_pill.add_css_class("gv-pedal-active")
        else:
            self._pedal_pill.remove_css_class("gv-pedal-active")

        self._vu_meter.update_levels(st.peak_l, st.peak_r)

        active_keys = [st.active_keys[i] for i in range(128)]
        key_tracks = [st.key_tracks[i] for i in range(128)]
        self._visualizer.update_playback_state(
            st.current_time, bool(st.sustain_down), active_keys, key_tracks
        )
        self._multitrack.update_playback_state(
            st.current_time, active_keys, key_tracks
        )
        return True

    def _on_close_request(self, _win: Gtk.Window) -> bool:
        if getattr(self, "_timer_id", None):
            GLib.source_remove(self._timer_id)
            self._timer_id = None
        self._save_settings()
        self._engine.destroy()
        return False


class GrandVirtuosoApp(Adw.Application):
    def __init__(self) -> None:
        super().__init__(
            application_id="io.grandvirtuoso.StudioPlayer",
            flags=Gio.ApplicationFlags.HANDLES_OPEN,
        )
        self._win: Optional[GrandVirtuosoWindow] = None

    def do_startup(self) -> None:
        Adw.Application.do_startup(self)
        Adw.StyleManager.get_default().set_color_scheme(Adw.ColorScheme.FORCE_DARK)
        if os.path.isfile(STYLES_PATH):
            provider = Gtk.CssProvider()
            provider.load_from_path(STYLES_PATH)
            display = Gdk.Display.get_default()
            if display:
                Gtk.StyleContext.add_provider_for_display(
                    display, provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
                )

    def do_activate(self) -> None:
        if not self._win:
            self._win = GrandVirtuosoWindow(self)
        self._win.present()

    def do_open(self, files: List[Gio.File], _n_files: int, _hint: str) -> None:
        paths = [f.get_path() for f in files if f.get_path()]
        if not self._win:
            self._win = GrandVirtuosoWindow(self, initial_files=paths)
        else:
            self._win.open_external_files(paths)
        self._win.present()


def main(argv: Optional[List[str]] = None) -> int:
    app = GrandVirtuosoApp()
    return app.run(argv)
