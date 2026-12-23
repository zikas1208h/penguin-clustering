"""Native Windows Desktop GUI for Antarctic Penguin Morphological Clustering (Bonus B2).

Runs directly on your PC using Tkinter + embedded Matplotlib (no web browser required).
Reuses the exact prediction, label-remapping, and CSV batch logic from app.py.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from app import load_bundle, predict_batch, predict_penguin

# Theme palette (matches the project dark slate theme)
BG = "#0b1220"
PANEL = "#121c2f"
PANEL_2 = "#18253e"
PLOT_BG = "#0d1628"
BORDER = "#263656"
TEXT = "#e6edf8"
MUTED = "#98a8c7"
ACCENT = "#38bdf8"
WARN = "#fbbf24"
CLUSTER_COLORS = ["#38bdf8", "#f59e0b", "#34d399"]

FEATURE_LABELS = {
    "bill_length_mm": "Bill Length (mm)",
    "bill_depth_mm": "Bill Depth (mm)",
    "flipper_length_mm": "Flipper Length (mm)",
    "body_mass_g": "Body Mass (g)",
}
FEATURE_STEPS = {
    "bill_length_mm": 0.1,
    "bill_depth_mm": 0.1,
    "flipper_length_mm": 1.0,
    "body_mass_g": 25.0,
}


class PenguinDesktopApp:
    """Tkinter desktop application for interactive Antarctic penguin clustering."""

    def __init__(self, root: tk.Tk, bundle: dict[str, Any]) -> None:
        self.root = root
        self.bundle = bundle
        self.feature_names: list[str] = bundle["feature_names"]
        self.bounds: dict[str, dict[str, float]] = bundle["feature_bounds"]
        self.profiles: dict[int, dict[str, Any]] = {
            int(k): v for k, v in bundle["cluster_profiles"].items()
        }
        self.model_meta: dict[str, dict[str, Any]] = bundle["model_metadata"]
        self.pca_points: list[dict[str, Any]] = bundle["pca_points"]
        self.ev_pct: list[float] = bundle["pca_explained_variance_pct"]

        self.morph_keys = [k for k, v in self.model_meta.items() if v["mode"] == "morphology"]
        self.morph_label_to_key = {self.model_meta[k]["label"]: k for k in self.morph_keys}
        self.morph_key_to_label = {k: self.model_meta[k]["label"] for k in self.morph_keys}

        self.mode_options = {
            "Pure Morphology (4 physical features)": "morphology",
            "Morphology + Island & Sex (Set B3)": "morphology_cat",
        }

        self.last_user_pca = [0.0, 0.0]
        self.last_batch_predictions: list[dict[str, Any]] = []
        self._suppress_trace = False

        self.mode_var = tk.StringVar(value="Pure Morphology (4 physical features)")
        self.model_var = tk.StringVar(value=self.morph_key_to_label[self.morph_keys[0]])
        self.island_var = tk.StringVar(value=bundle["categorical_options"]["island"][0])
        self.sex_var = tk.StringVar(value=bundle["categorical_options"]["sex"][0])

        self.num_vars: dict[str, tk.StringVar] = {}
        self.scale_vars: dict[str, tk.DoubleVar] = {}

        self._configure_window()
        self._configure_styles()
        self._build_layout()
        self._load_sample(self.profiles[0]["representative_sample"])

    def _configure_window(self) -> None:
        self.root.title("Antarctic Penguin Clustering — Desktop App")
        self.root.geometry("1260x810")
        self.root.minsize(1060, 680)
        self.root.configure(bg=BG)

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground=PANEL_2, background=PANEL_2, foreground=TEXT, arrowcolor=TEXT)
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", PANEL_2), ("disabled", "#101827")],
            foreground=[("readonly", TEXT), ("disabled", "#64748b")],
            selectbackground=[("readonly", PANEL_2)],
            selectforeground=[("readonly", TEXT)],
        )
        style.configure(
            "Penguin.Treeview",
            background=PLOT_BG,
            fieldbackground=PLOT_BG,
            foreground=TEXT,
            bordercolor=BORDER,
            rowheight=23,
            font=("Segoe UI", 9),
        )
        style.configure(
            "Penguin.Treeview.Heading",
            background=PANEL_2,
            foreground=TEXT,
            relief="flat",
            font=("Segoe UI", 9, "bold"),
        )
        style.map("Penguin.Treeview", background=[("selected", "#1d4ed8")], foreground=[("selected", "#ffffff")])
        style.configure("Vertical.TScrollbar", background=PANEL_2, troughcolor=PLOT_BG, arrowcolor=TEXT)

    def _make_card(self, parent: tk.Widget, padx: int = 14, pady: int = 12) -> tk.Frame:
        return tk.Frame(
            parent,
            bg=PANEL,
            highlightbackground=BORDER,
            highlightthickness=1,
            padx=padx,
            pady=pady,
        )

    def _build_layout(self) -> None:
        # Header bar
        header = tk.Frame(self.root, bg="#0d1628", highlightbackground=BORDER, highlightthickness=1, padx=18, pady=12)
        header.pack(fill=tk.X)

        left_h = tk.Frame(header, bg="#0d1628")
        left_h.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tk.Label(
            left_h,
            text="Antarctic Penguin Clustering — Desktop App",
            bg="#0d1628",
            fg=TEXT,
            font=("Segoe UI", 15, "bold"),
        ).pack(anchor="w")
        tk.Label(
            left_h,
            text="Native Windows App • Trained on Palmer Station LTER raw survey (penguins_raw.csv) • Zero label leakage",
            bg="#0d1628",
            fg=MUTED,
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(2, 0))

        self.badge_lbl = tk.Label(
            header,
            text="Loading...",
            bg=PANEL_2,
            fg=ACCENT,
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=6,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        self.badge_lbl.pack(side=tk.RIGHT)

        # Body grid
        body = tk.Frame(self.root, bg=BG, padx=14, pady=12)
        body.pack(fill=tk.BOTH, expand=True)
        body.grid_columnconfigure(0, weight=0, minsize=345)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        # Left sidebar
        sidebar = self._make_card(body, padx=14, pady=12)
        sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        self._build_sidebar(sidebar)

        # Right dashboard
        right = tk.Frame(body, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=0)
        right.grid_rowconfigure(1, weight=3)
        right.grid_rowconfigure(2, weight=2)

        self._build_result_card(right)
        self._build_middle_area(right)
        self._build_batch_area(right)

    def _build_sidebar(self, parent: tk.Frame) -> None:
        tk.Label(parent, text="Model & Penguin Inputs", bg=PANEL, fg=TEXT, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 8))

        # Feature mode
        tk.Label(parent, text="Feature Mode", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")
        self.mode_cb = ttk.Combobox(parent, textvariable=self.mode_var, values=list(self.mode_options.keys()), state="readonly")
        self.mode_cb.pack(fill=tk.X, pady=(2, 8))
        self.mode_cb.bind("<<ComboboxSelected>>", self._on_mode_change)

        # Model switcher
        tk.Label(parent, text="Clustering Model", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")
        self.model_cb = ttk.Combobox(parent, textvariable=self.model_var, values=list(self.morph_label_to_key.keys()), state="readonly")
        self.model_cb.pack(fill=tk.X, pady=(2, 8))
        self.model_cb.bind("<<ComboboxSelected>>", lambda _e: self.update_prediction())

        # Island & Sex dropdowns
        cat_row = tk.Frame(parent, bg=PANEL)
        cat_row.pack(fill=tk.X, pady=(0, 10))
        cat_row.grid_columnconfigure(0, weight=1)
        cat_row.grid_columnconfigure(1, weight=1)

        isl_box = tk.Frame(cat_row, bg=PANEL)
        isl_box.grid(row=0, column=0, sticky="ew", padx=(0, 5))
        tk.Label(isl_box, text="Island", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")
        isl_cb = ttk.Combobox(isl_box, textvariable=self.island_var, values=self.bundle["categorical_options"]["island"], state="readonly")
        isl_cb.pack(fill=tk.X, pady=(2, 0))
        isl_cb.bind("<<ComboboxSelected>>", lambda _e: self.update_prediction())

        sex_box = tk.Frame(cat_row, bg=PANEL)
        sex_box.grid(row=0, column=1, sticky="ew", padx=(5, 0))
        tk.Label(sex_box, text="Sex", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w")
        sex_cb = ttk.Combobox(sex_box, textvariable=self.sex_var, values=self.bundle["categorical_options"]["sex"], state="readonly")
        sex_cb.pack(fill=tk.X, pady=(2, 0))
        sex_cb.bind("<<ComboboxSelected>>", lambda _e: self.update_prediction())

        # Preset buttons
        tk.Label(parent, text="Quick Sample Presets", bg=PANEL, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(0, 3))
        preset_row = tk.Frame(parent, bg=PANEL)
        preset_row.pack(fill=tk.X, pady=(0, 10))
        for idx, cid in enumerate(sorted(self.profiles.keys())):
            prof = self.profiles[cid]
            preset_row.grid_columnconfigure(idx, weight=1)
            btn = tk.Button(
                preset_row,
                text=f"C{cid} ({prof['posthoc_species']})",
                bg=PANEL_2,
                fg=TEXT,
                activebackground="#233658",
                activeforeground=TEXT,
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                highlightbackground=CLUSTER_COLORS[cid % 3],
                highlightthickness=1,
                pady=5,
                cursor="hand2",
                command=lambda s=prof["representative_sample"]: self._load_sample(s),
            )
            btn.grid(row=0, column=idx, sticky="ew", padx=(0 if idx == 0 else 3, 0 if idx == 2 else 3))

        # 4 physical feature sliders + entries
        for fname in self.feature_names:
            b = self.bounds[fname]
            pad_min = float(int(b["min"] * 0.9))
            pad_max = float(int(b["max"] * 1.1) + 1)
            step = FEATURE_STEPS.get(fname, 0.1)
            init_val = round(b["median"], 1)

            f_box = tk.Frame(parent, bg=PANEL)
            f_box.pack(fill=tk.X, pady=(0, 8))

            top = tk.Frame(f_box, bg=PANEL)
            top.pack(fill=tk.X)
            tk.Label(top, text=FEATURE_LABELS.get(fname, fname), bg=PANEL, fg=TEXT, font=("Segoe UI", 9, "bold")).pack(side=tk.LEFT)

            nvar = tk.StringVar(value=f"{init_val:.1f}")
            svar = tk.DoubleVar(value=init_val)
            self.num_vars[fname] = nvar
            self.scale_vars[fname] = svar

            entry = tk.Entry(
                top,
                textvariable=nvar,
                width=8,
                justify="right",
                bg=PANEL_2,
                fg=TEXT,
                insertbackground=TEXT,
                relief="flat",
                highlightbackground=BORDER,
                highlightthickness=1,
                font=("Segoe UI", 9),
            )
            entry.pack(side=tk.RIGHT, ipady=2)
            entry.bind("<Return>", lambda _e, f=fname: self._on_entry_commit(f))
            entry.bind("<FocusOut>", lambda _e, f=fname: self._on_entry_commit(f))

            scale = tk.Scale(
                f_box,
                from_=pad_min,
                to=pad_max,
                resolution=step,
                orient=tk.HORIZONTAL,
                variable=svar,
                showvalue=False,
                bg=PANEL,
                troughcolor=PANEL_2,
                activebackground=ACCENT,
                highlightthickness=0,
                bd=0,
                sliderlength=16,
                command=lambda val, f=fname: self._on_scale_change(f, val),
            )
            scale.pack(fill=tk.X, pady=(1, 0))

            hint = tk.Frame(f_box, bg=PANEL)
            hint.pack(fill=tk.X)
            tk.Label(hint, text=f"Min: {b['min']:.1f}", bg=PANEL, fg=MUTED, font=("Segoe UI", 7)).pack(side=tk.LEFT)
            tk.Label(hint, text=f"Mean: {b['mean']:.1f}", bg=PANEL, fg=MUTED, font=("Segoe UI", 7)).pack(side=tk.LEFT, expand=True)
            tk.Label(hint, text=f"Max: {b['max']:.1f}", bg=PANEL, fg=MUTED, font=("Segoe UI", 7)).pack(side=tk.RIGHT)

        # Predict button
        tk.Button(
            parent,
            text="Assign Cluster",
            bg="#0284c7",
            fg="#ffffff",
            activebackground="#0369a1",
            activeforeground="#ffffff",
            relief="flat",
            font=("Segoe UI", 10, "bold"),
            pady=7,
            cursor="hand2",
            command=self.update_prediction,
        ).pack(fill=tk.X, pady=(4, 6))

        # Warning label
        self.warn_lbl = tk.Label(
            parent,
            text="",
            bg="#3b2f13",
            fg=WARN,
            font=("Segoe UI", 8),
            wraplength=305,
            justify="left",
            padx=8,
            pady=5,
        )

        # Separator + Batch CSV controls
        tk.Frame(parent, bg=BORDER, height=1).pack(fill=tk.X, pady=(10, 8))
        tk.Label(parent, text="Batch CSV Prediction", bg=PANEL, fg=TEXT, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))

        bgrid = tk.Frame(parent, bg=PANEL)
        bgrid.pack(fill=tk.X)
        bgrid.grid_columnconfigure(0, weight=1)
        bgrid.grid_columnconfigure(1, weight=1)

        btn_specs = [
            (0, 0, "Upload CSV...", self._upload_csv),
            (0, 1, "Load 10-Row Sample", self._load_sample_batch),
            (1, 0, "Save Clustered CSV...", self._save_batch_csv),
            (1, 1, "Clear Batch", self._clear_batch),
        ]
        self.save_csv_btn: tk.Button | None = None
        for r, c, label, cmd in btn_specs:
            b = tk.Button(
                bgrid,
                text=label,
                bg=PANEL_2,
                fg=TEXT,
                activebackground="#233658",
                activeforeground=TEXT,
                relief="flat",
                font=("Segoe UI", 8, "bold"),
                pady=5,
                cursor="hand2",
                command=cmd,
            )
            b.grid(row=r, column=c, sticky="ew", padx=(0 if c == 0 else 3, 0 if c == 1 else 3), pady=2)
            if "Save Clustered" in label:
                self.save_csv_btn = b
                b.config(state=tk.DISABLED)

    def _build_result_card(self, parent: tk.Frame) -> None:
        card = self._make_card(parent, padx=16, pady=11)
        card.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        top = tk.Frame(card, bg=PANEL)
        top.pack(fill=tk.X)

        left = tk.Frame(top, bg=PANEL)
        left.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.pill_lbl = tk.Label(
            left,
            text="Cluster -",
            bg=CLUSTER_COLORS[0],
            fg="#09111e",
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=2,
        )
        self.pill_lbl.pack(anchor="w")

        self.persona_lbl = tk.Label(left, text="", bg=PANEL, fg=TEXT, font=("Segoe UI", 14, "bold"))
        self.persona_lbl.pack(anchor="w", pady=(3, 0))
        self.desc_lbl = tk.Label(left, text="", bg=PANEL, fg=MUTED, font=("Segoe UI", 9))
        self.desc_lbl.pack(anchor="w")
        self.posthoc_lbl = tk.Label(left, text="", bg=PANEL, fg="#cbd5e1", font=("Segoe UI", 8))
        self.posthoc_lbl.pack(anchor="w", pady=(2, 0))

        right = tk.Frame(top, bg=PANEL)
        right.pack(side=tk.RIGHT)
        self.score_type_lbl = tk.Label(right, text="Posterior Probability", bg=PANEL, fg=MUTED, font=("Segoe UI", 8))
        self.score_type_lbl.pack(anchor="e")
        self.conf_lbl = tk.Label(right, text="--%", bg=PANEL, fg=ACCENT, font=("Segoe UI", 22, "bold"))
        self.conf_lbl.pack(anchor="e")

        # 3 Horizontal Probability Bars
        bars_frame = tk.Frame(card, bg=PANEL)
        bars_frame.pack(fill=tk.X, pady=(8, 0))
        self.bar_labels: list[tk.Label] = []
        self.bar_canvases: list[tk.Canvas] = []
        self.bar_pcts: list[tk.Label] = []
        for idx in range(3):
            row = tk.Frame(bars_frame, bg=PANEL)
            row.pack(fill=tk.X, pady=2)
            sp = self.profiles[idx]["posthoc_species"]
            lbl = tk.Label(row, text=f"C{idx}: {sp}-like", width=16, anchor="w", bg=PANEL, fg=TEXT, font=("Segoe UI", 8, "bold"))
            lbl.pack(side=tk.LEFT)
            cv = tk.Canvas(row, height=11, bg=PANEL_2, highlightthickness=0)
            cv.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
            pct = tk.Label(row, text="0.0%", width=7, anchor="e", bg=PANEL, fg=TEXT, font=("Segoe UI", 8))
            pct.pack(side=tk.RIGHT)
            self.bar_labels.append(lbl)
            self.bar_canvases.append(cv)
            self.bar_pcts.append(pct)

    def _build_middle_area(self, parent: tk.Frame) -> None:
        mid = tk.Frame(parent, bg=BG)
        mid.grid(row=1, column=0, sticky="nsew", pady=(0, 10))
        mid.grid_columnconfigure(0, weight=3)
        mid.grid_columnconfigure(1, weight=2)
        mid.grid_rowconfigure(0, weight=1)

        # Matplotlib 2D PCA plot card
        plot_card = self._make_card(mid, padx=10, pady=8)
        plot_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        tk.Label(plot_card, text="2D PCA Cluster Map (Input = ★, Batch CSV = ◆)", bg=PANEL, fg=TEXT, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 4))

        self.fig = Figure(figsize=(5.6, 3.3), dpi=100, facecolor=PANEL)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_facecolor(PLOT_BG)
        self.canvas_pca = FigureCanvasTkAgg(self.fig, master=plot_card)
        self.canvas_pca.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Input vs Cluster Profile table card
        comp_card = self._make_card(mid, padx=10, pady=8)
        comp_card.grid(row=0, column=1, sticky="nsew")
        tk.Label(comp_card, text="Input vs. Assigned Cluster Profile", bg=PANEL, fg=TEXT, font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(0, 6))

        cols = ("feature", "input", "cluster")
        self.comp_tree = ttk.Treeview(comp_card, columns=cols, show="headings", style="Penguin.Treeview", height=5)
        self.comp_tree.heading("feature", text="Feature")
        self.comp_tree.heading("input", text="Input")
        self.comp_tree.heading("cluster", text="Mean ± SD")
        self.comp_tree.column("feature", width=130, anchor="w")
        self.comp_tree.column("input", width=68, anchor="e")
        self.comp_tree.column("cluster", width=115, anchor="e")
        self.comp_tree.pack(fill=tk.BOTH, expand=True)

    def _build_batch_area(self, parent: tk.Frame) -> None:
        batch_card = self._make_card(parent, padx=12, pady=8)
        batch_card.grid(row=2, column=0, sticky="nsew")

        head = tk.Frame(batch_card, bg=PANEL)
        head.pack(fill=tk.X, pady=(0, 5))
        tk.Label(head, text="Batch CSV Results", bg=PANEL, fg=TEXT, font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT)
        self.batch_status_lbl = tk.Label(head, text="No batch loaded yet. Click 'Upload CSV...' or 'Load 10-Row Sample'.", bg=PANEL, fg=MUTED, font=("Segoe UI", 8))
        self.batch_status_lbl.pack(side=tk.RIGHT)

        tframe = tk.Frame(batch_card, bg=PANEL)
        tframe.pack(fill=tk.BOTH, expand=True)

        bcols = ("idx", "bl", "bd", "fl", "bm", "isl_sex", "cluster", "score")
        self.batch_tree = ttk.Treeview(tframe, columns=bcols, show="headings", style="Penguin.Treeview", height=6)
        headings = [
            ("idx", "#", 38, "center"),
            ("bl", "Bill Len", 68, "e"),
            ("bd", "Bill Depth", 70, "e"),
            ("fl", "Flipper", 64, "e"),
            ("bm", "Mass (g)", 72, "e"),
            ("isl_sex", "Island / Sex", 125, "w"),
            ("cluster", "Cluster & Group", 150, "w"),
            ("score", "Score", 68, "e"),
        ]
        for col_id, title, w, anc in headings:
            self.batch_tree.heading(col_id, text=title)
            self.batch_tree.column(col_id, width=w, anchor=anc)

        sb = ttk.Scrollbar(tframe, orient=tk.VERTICAL, command=self.batch_tree.yview)
        self.batch_tree.configure(yscrollcommand=sb.set)
        self.batch_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

    # -------------------- Event Handlers --------------------

    def _active_mode_and_model(self) -> tuple[str, str]:
        mode = self.mode_options[self.mode_var.get()]
        model_key = self.morph_label_to_key[self.model_var.get()]
        return mode, model_key

    def _on_mode_change(self, _event: Any = None) -> None:
        is_cat = self.mode_options[self.mode_var.get()] == "morphology_cat"
        self.model_cb.config(state="disabled" if is_cat else "readonly")
        self.update_prediction()

    def _on_scale_change(self, fname: str, val: str) -> None:
        if self._suppress_trace:
            return
        try:
            fval = float(val)
        except ValueError:
            return
        self.num_vars[fname].set(f"{fval:.1f}" if FEATURE_STEPS[fname] < 1 else f"{fval:.0f}")
        self.update_prediction()

    def _on_entry_commit(self, fname: str) -> None:
        if self._suppress_trace:
            return
        try:
            fval = float(self.num_vars[fname].get())
        except ValueError:
            return
        self._suppress_trace = True
        self.scale_vars[fname].set(fval)
        self._suppress_trace = False
        self.update_prediction()

    def _load_sample(self, sample: dict[str, Any]) -> None:
        self._suppress_trace = True
        for fname in self.feature_names:
            val = float(sample[fname])
            self.scale_vars[fname].set(val)
            self.num_vars[fname].set(f"{val:.1f}" if FEATURE_STEPS[fname] < 1 else f"{val:.0f}")
        if "island" in sample:
            self.island_var.set(str(sample["island"]))
        if "sex" in sample:
            self.sex_var.set(str(sample["sex"]))
        self._suppress_trace = False
        self.update_prediction()

    def _current_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "island": self.island_var.get(),
            "sex": self.sex_var.get(),
        }
        for fname in self.feature_names:
            payload[fname] = float(self.num_vars[fname].get())
        return payload

    def update_prediction(self) -> dict[str, Any] | None:
        mode, model_key = self._active_mode_and_model()
        meta_key = "cat_kmeans" if mode == "morphology_cat" else model_key
        mm = self.model_meta[meta_key]
        self.badge_lbl.config(
            text=f"{mm['label']}  |  Sil {mm['silhouette']}  |  ARI {mm['posthoc_ari']}  |  Acc {mm['posthoc_accuracy']*100:.1f}%"
        )

        try:
            payload = self._current_payload()
            res = predict_penguin(self.bundle, payload, model_key=model_key, feature_mode=mode)
        except ValueError as exc:
            self.warn_lbl.config(text=f"Input error: {exc}")
            self.warn_lbl.pack(fill=tk.X, pady=(2, 0))
            return None

        cid = res["predicted_cluster"]
        prof = self.profiles[cid]
        color = CLUSTER_COLORS[cid % 3]

        self.pill_lbl.config(text=f"Cluster {cid} (n = {prof['count']})", bg=color)
        self.persona_lbl.config(text=prof["persona"])
        self.desc_lbl.config(text=prof["description"])
        self.posthoc_lbl.config(
            text=f"Model: {self.model_meta[res['model_used']]['label']}  •  Post-hoc reference: predominantly {prof['posthoc_species']}"
        )
        self.score_type_lbl.config(text=res["score_type"])
        self.conf_lbl.config(text=f"{res['confidence']*100:.1f}%")

        # Update probability bars
        self.root.update_idletasks()
        for idx, prob in enumerate(res["probabilities"]):
            cv = self.bar_canvases[idx]
            w = max(cv.winfo_width(), 220)
            cv.delete("all")
            cv.create_rectangle(0, 0, int(w * prob), 11, fill=CLUSTER_COLORS[idx % 3], width=0)
            self.bar_pcts[idx].config(text=f"{prob*100:.1f}%")

        # Warnings
        if res["warnings"]:
            self.warn_lbl.config(text="Out-of-range note: " + " | ".join(res["warnings"]))
            self.warn_lbl.pack(fill=tk.X, pady=(2, 0))
        else:
            self.warn_lbl.pack_forget()

        # Comparison table
        for item in self.comp_tree.get_children():
            self.comp_tree.delete(item)
        for fname in self.feature_names:
            self.comp_tree.insert(
                "",
                tk.END,
                values=(
                    FEATURE_LABELS.get(fname, fname),
                    f"{payload[fname]:.1f}",
                    f"{prof['means'][fname]:.1f} ± {prof['stds'][fname]:.1f}",
                ),
            )

        self.last_user_pca = res["pca_coords"]
        self._redraw_pca()
        return res

    def _redraw_pca(self) -> None:
        self.ax.clear()
        self.ax.set_facecolor(PLOT_BG)

        # Training points per cluster
        for cid in sorted(self.profiles.keys()):
            xs = [p["pc1"] for p in self.pca_points if p["cluster"] == cid]
            ys = [p["pc2"] for p in self.pca_points if p["cluster"] == cid]
            self.ax.scatter(
                xs,
                ys,
                s=22,
                alpha=0.48,
                color=CLUSTER_COLORS[cid % 3],
                edgecolors="none",
                label=f"C{cid}: {self.profiles[cid]['posthoc_species']}-like",
            )

        # Batch CSV diamonds
        if self.last_batch_predictions:
            for cid in sorted(self.profiles.keys()):
                bxs = [r["pca_coords"][0] for r in self.last_batch_predictions if r["predicted_cluster"] == cid]
                bys = [r["pca_coords"][1] for r in self.last_batch_predictions if r["predicted_cluster"] == cid]
                if bxs:
                    self.ax.scatter(
                        bxs,
                        bys,
                        s=64,
                        marker="D",
                        color=CLUSTER_COLORS[cid % 3],
                        edgecolors="#0b1220",
                        linewidths=1.2,
                        zorder=5,
                    )

        # Current user penguin star
        self.ax.scatter(
            [self.last_user_pca[0]],
            [self.last_user_pca[1]],
            s=230,
            marker="*",
            color="#ffffff",
            edgecolors="#09111e",
            linewidths=1.2,
            zorder=6,
            label="Your Input",
        )

        self.ax.axhline(0, color=BORDER, linewidth=0.8)
        self.ax.axvline(0, color=BORDER, linewidth=0.8)
        self.ax.set_xlabel(f"PC1 ({self.ev_pct[0]}% var)", color=MUTED, fontsize=8.5)
        self.ax.set_ylabel(f"PC2 ({self.ev_pct[1]}% var)", color=MUTED, fontsize=8.5)
        self.ax.tick_params(colors=MUTED, labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_edgecolor(BORDER)
        self.ax.legend(facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT, fontsize=7.5, loc="best")
        self.fig.tight_layout(pad=0.8)
        self.canvas_pca.draw_idle()

    # -------------------- Batch CSV Actions --------------------

    def _apply_batch_result(self, data: dict[str, Any]) -> None:
        self.last_batch_predictions = data["predictions"]
        counts = data["cluster_counts"]
        self.batch_status_lbl.config(
            text=(
                f"Model: {data['model_used']}  •  Predicted: {data['predicted_rows']}/{data['total_rows']}  •  "
                f"Skipped: {data['skipped_rows']}  •  C0: {counts['0']}  C1: {counts['1']}  C2: {counts['2']}"
            ),
            fg=TEXT,
        )
        for item in self.batch_tree.get_children():
            self.batch_tree.delete(item)
        for r in self.last_batch_predictions:
            self.batch_tree.insert(
                "",
                tk.END,
                values=(
                    r["row_index"],
                    f"{r['bill_length_mm']:.1f}",
                    f"{r['bill_depth_mm']:.1f}",
                    f"{r['flipper_length_mm']:.0f}",
                    f"{r['body_mass_g']:.0f}",
                    f"{r['island']} / {r['sex']}",
                    f"C{r['predicted_cluster']} ({r['posthoc_species']}-like)",
                    f"{r['confidence']*100:.1f}%",
                ),
            )
        if self.save_csv_btn is not None:
            self.save_csv_btn.config(state=tk.NORMAL)
        self._redraw_pca()

    def _upload_csv(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Penguin Measurements CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8-sig")
            mode, model_key = self._active_mode_and_model()
            data = predict_batch(self.bundle, csv_text=text, model_key=model_key, feature_mode=mode)
            self._apply_batch_result(data)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Batch CSV Error", str(exc))

    def _load_sample_batch(self) -> dict[str, Any] | None:
        mode, model_key = self._active_mode_and_model()
        try:
            data = predict_batch(
                self.bundle,
                rows=self.bundle["sample_batch_rows"],
                model_key=model_key,
                feature_mode=mode,
            )
            self._apply_batch_result(data)
            return data
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Sample Batch Error", str(exc))
            return None

    def _save_batch_csv(self) -> None:
        if not self.last_batch_predictions:
            return
        path = filedialog.asksaveasfilename(
            title="Save Clustered Predictions CSV",
            defaultextension=".csv",
            initialfile="clustered_penguins.csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not path:
            return
        headers = [
            "row_index",
            "bill_length_mm",
            "bill_depth_mm",
            "flipper_length_mm",
            "body_mass_g",
            "island",
            "sex",
            "predicted_cluster",
            "persona",
            "posthoc_species",
            "confidence",
            "pc1",
            "pc2",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for r in self.last_batch_predictions:
                writer.writerow([
                    r["row_index"],
                    r["bill_length_mm"],
                    r["bill_depth_mm"],
                    r["flipper_length_mm"],
                    r["body_mass_g"],
                    r["island"],
                    r["sex"],
                    r["predicted_cluster"],
                    r["persona"],
                    r["posthoc_species"],
                    r["confidence"],
                    r["pca_coords"][0],
                    r["pca_coords"][1],
                ])
        messagebox.showinfo("Saved", f"Saved {len(self.last_batch_predictions)} clustered rows to:\n{path}")

    def _clear_batch(self) -> None:
        self.last_batch_predictions = []
        for item in self.batch_tree.get_children():
            self.batch_tree.delete(item)
        self.batch_status_lbl.config(
            text="No batch loaded yet. Click 'Upload CSV...' or 'Load 10-Row Sample'.",
            fg=MUTED,
        )
        if self.save_csv_btn is not None:
            self.save_csv_btn.config(state=tk.DISABLED)
        self._redraw_pca()


def run_smoke_test(app: PenguinDesktopApp) -> None:
    """Exercise all models, categorical mode, sample batch CSV, and PCA redraw headlessly."""
    for mk in app.morph_keys:
        app.mode_var.set("Pure Morphology (4 physical features)")
        app.model_var.set(app.morph_key_to_label[mk])
        res = app.update_prediction()
        assert res is not None and res["model_used"] == mk, f"Model check failed for {mk}"
        assert abs(sum(res["probabilities"]) - 1.0) < 1e-5

    app.mode_var.set("Morphology + Island & Sex (Set B3)")
    cat_res = app.update_prediction()
    assert cat_res is not None and cat_res["model_used"] == "cat_kmeans"

    batch = app._load_sample_batch()
    assert batch is not None and batch["predicted_rows"] == 10
    app._clear_batch()
    print("SMOKE_TEST_OK")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the native Desktop Antarctic Penguin Clustering GUI.")
    parser.add_argument("--smoke-test", action="store_true", help="Verify UI + predictions headlessly and exit.")
    args = parser.parse_args()

    bundle = load_bundle()
    root = tk.Tk()
    if args.smoke_test:
        root.withdraw()
    app = PenguinDesktopApp(root, bundle)

    if args.smoke_test:
        run_smoke_test(app)
        root.destroy()
        return

    root.mainloop()


if __name__ == "__main__":
    main()
