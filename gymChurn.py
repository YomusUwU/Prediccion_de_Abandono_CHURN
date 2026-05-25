"""
=============================================================
PROYECTO: PREDICCIÓN DE ABANDONO (CHURN) EN GIMNASIOS
Materia: Aprendizaje Automático
Integrantes:
  - Rueda Segundo Fabiola
  - Santos Alejandre José Antonio
=============================================================
Librerias requeridas:
    pip install scikit-learn pandas numpy openpyxl
=============================================================
"""

import os
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import pickle
import warnings

warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "datasetProyecto.csv")
MODEL_PATH = os.path.join(BASE_DIR, "datasetProyecto_model.pkl")


# ═══════════════════════════════════════════════════════════
# 1. GENERACIÓN DE DATASET SINTÉTICO
# ═══════════════════════════════════════════════════════════
def generate_gym_dataset(n=100000):
    edad = np.random.randint(18, 65, n)
    sexo = np.random.choice(["M", "F"], n, p=[0.45, 0.55])
    tipo_membresia = np.random.choice(
        ["Básica", "Estándar", "Premium"], n, p=[0.41, 0.37, 0.22]
    )
    costo_membresia = np.where(
        tipo_membresia == "Básica",
        np.random.randint(279, 320, n),
        np.where(
            tipo_membresia == "Estándar",
            np.random.randint(479, 520, n),
            np.random.randint(779, 820, n),
        ),
    )
    antiguedad_meses = np.random.exponential(20, n).clip(1, 60).astype(int)
    duracion_contrato_meses = np.random.choice(
        [1, 3, 6, 12], n, p=[0.15, 0.20, 0.40, 0.25]
    )
    metodo_pago = np.random.choice(
        ["Tarjeta", "Transferencia", "Efectivo", "Domiciliación"],
        n,
        p=[0.31, 0.29, 0.23, 0.17],
    )
    referido_amigo = np.random.binomial(1, 0.39, n)
    renovacion_automatica = np.random.binomial(1, 0.77, n)
    uso_entrenador_personal = np.random.binomial(1, 0.31, n)
    freq_base = np.where(
        tipo_membresia == "Premium",
        4.0,
        np.where(tipo_membresia == "Estándar", 3.2, 2.5),
    )
    frecuencia_asistencia_semanal = (
        np.random.normal(freq_base, 1.5, n).clip(0, 6).round(0).astype(int)
    )
    dias_desde_ultima_visita = np.random.exponential(45, n).clip(1, 90).astype(int)
    clases_grupales_asistidas = np.random.poisson(7, n).clip(0, 19)
    pagos_atrasados = np.random.binomial(1, 0.20, n)
    meses_mora = np.where(pagos_atrasados == 1, np.random.randint(1, 6, n), 0)
    quejas_registradas = np.random.poisson(2.2, n).clip(0, 10).astype(int)
    satisf_base = 7.0 - 0.3 * quejas_registradas + 0.2 * frecuencia_asistencia_semanal
    nivel_satisfaccion = (
        np.random.normal(satisf_base, 1.5, n).clip(1, 10).round(0).astype(int)
    )

    churn_score = (
        -0.80 * frecuencia_asistencia_semanal
        + 0.50 * dias_desde_ultima_visita / 10
        + 0.90 * meses_mora
        + 0.60 * pagos_atrasados
        - 0.70 * nivel_satisfaccion / 10
        + 0.35 * quejas_registradas / 10
        - 0.40 * renovacion_automatica
        - 0.30 * referido_amigo
        - 0.25 * uso_entrenador_personal
        - 0.30 * (tipo_membresia == "Premium").astype(int)
        + 0.20 * (tipo_membresia == "Básica").astype(int)
        - 0.20 * np.log1p(antiguedad_meses) / 5
        + 0.15 * (metodo_pago == "Efectivo").astype(int)
        + np.random.normal(0, 0.6, n)
    )
    abandono_churn = (1 / (1 + np.exp(-churn_score)) > 0.50).astype(int)

    return pd.DataFrame(
        {
            "id_socio": range(1001, 1001 + n),
            "edad": edad,
            "sexo": sexo,
            "tipo_membresia": tipo_membresia,
            "antiguedad_meses": antiguedad_meses,
            "duracion_contrato_meses": duracion_contrato_meses,
            "referido_amigo": referido_amigo,
            "costo_membresia": costo_membresia,
            "metodo_pago": metodo_pago,
            "renovacion_automatica": renovacion_automatica,
            "frecuencia_asistencia_semanal": frecuencia_asistencia_semanal,
            "dias_desde_ultima_visita": dias_desde_ultima_visita,
            "clases_grupales_asistidas": clases_grupales_asistidas,
            "uso_entrenador_personal": uso_entrenador_personal,
            "pagos_atrasados": pagos_atrasados,
            "meses_mora": meses_mora,
            "quejas_registradas": quejas_registradas,
            "nivel_satisfaccion": nivel_satisfaccion,
            "abandono_churn": abandono_churn,
        }
    )


# ═══════════════════════════════════════════════════════════
# 2. FEATURES
# ═══════════════════════════════════════════════════════════
FEATURES = [
    "edad",
    "sexo_enc",
    "membresia_enc",
    "antiguedad_meses",
    "duracion_contrato_meses",
    "referido_amigo",
    "costo_membresia",
    "metodo_pago_enc",
    "renovacion_automatica",
    "frecuencia_asistencia_semanal",
    "dias_desde_ultima_visita",
    "clases_grupales_asistidas",
    "uso_entrenador_personal",
    "pagos_atrasados",
    "meses_mora",
    "quejas_registradas",
    "nivel_satisfaccion",
]

NAMES_ES = {
    "edad": "Edad",
    "sexo_enc": "Sexo",
    "membresia_enc": "Tipo Membresía",
    "antiguedad_meses": "Antigüedad (meses)",
    "duracion_contrato_meses": "Duración Contrato",
    "referido_amigo": "Referido por Amigo",
    "costo_membresia": "Costo Membresía",
    "metodo_pago_enc": "Método de Pago",
    "renovacion_automatica": "Renovación Automática",
    "frecuencia_asistencia_semanal": "Asistencia Semanal",
    "dias_desde_ultima_visita": "Días Última Visita",
    "clases_grupales_asistidas": "Clases Grupales",
    "uso_entrenador_personal": "Entrenador Personal",
    "pagos_atrasados": "Pagos Atrasados",
    "meses_mora": "Meses en Mora",
    "quejas_registradas": "Quejas Registradas",
    "nivel_satisfaccion": "Nivel Satisfacción",
}


# ═══════════════════════════════════════════════════════════
# 3. PIPELINE DE ENTRENAMIENTO
# ═══════════════════════════════════════════════════════════
def train_model(log):
    log("=" * 56)
    log("  PROYECTO: PREDICCIÓN DE CHURN EN GIMNASIOS")
    log("=" * 56)

    log("\n[1/5] Generando dataset de 100,000 socios...")
    df = generate_gym_dataset(100000)
    df.to_csv(DATA_PATH, index=False)
    vc = df["abandono_churn"].value_counts()
    log(f"  ✓ Dataset guardado → {DATA_PATH}")
    log(f"  Total registros : {len(df):,}")
    log(f"  Activos (0)     : {vc[0]:,}  ({vc[0]/len(df)*100:.1f}%)")
    log(f"  Churn   (1)     : {vc[1]:,}  ({vc[1]/len(df)*100:.1f}%)")
    log(f"\n  Variables utilizadas ({len(FEATURES)}):")
    for f in FEATURES:
        log(f"    • {NAMES_ES[f]}")

    log("\n[2/5] Preprocesando datos...")
    le_sexo = LabelEncoder()
    le_memb = LabelEncoder()
    le_metodo = LabelEncoder()
    df["sexo_enc"] = le_sexo.fit_transform(df["sexo"])
    df["membresia_enc"] = le_memb.fit_transform(df["tipo_membresia"])
    df["metodo_pago_enc"] = le_metodo.fit_transform(df["metodo_pago"])

    X = df[FEATURES]
    y = df["abandono_churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)
    log(f"  División: 80% entrenamiento / 20% prueba")
    log(f"  Train : {len(X_train):,} muestras  (Churn: {y_train.mean()*100:.1f}%)")
    log(f"  Test  : {len(X_test):,} muestras  (Churn: {y_test.mean()*100:.1f}%)")

    log("\n[3/5] Comparando algoritmos (validación cruzada 5-fold)...")
    log("  Nota: SVM y Gradient Boosting se evalúan sobre muestra de 10,000")
    log("        registros por eficiencia computacional con 100,000 socios.")
    log("  " + "─" * 50)

    # Muestra reducida para modelos lentos con datasets grandes
    idx_sub = np.random.RandomState(42).choice(len(X_tr), size=10000, replace=False)
    X_tr_sub = X_tr[idx_sub]
    y_tr_sub = y_train.iloc[idx_sub]

    modelos = {
        "Regresión Logística": (
            LogisticRegression(random_state=42, max_iter=500),
            X_tr,
            y_train,
        ),
        "Árbol de Decisión": (DecisionTreeClassifier(random_state=42), X_tr, y_train),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_estimators=100, n_jobs=-1),
            X_tr,
            y_train,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=42),
            X_tr_sub,
            y_tr_sub,
        ),
        "SVM": (SVC(random_state=42, probability=True), X_tr_sub, y_tr_sub),
    }
    for nombre, (modelo, Xm, ym) in modelos.items():
        scores = cross_val_score(modelo, Xm, ym, cv=5, scoring="f1", n_jobs=-1)
        marca = "  ★" if nombre == "Random Forest" else "   "
        nota = " (muestra 10k)" if nombre in ("Gradient Boosting", "SVM") else ""
        log(f"{marca} {nombre:<25}  F1={scores.mean():.4f} ± {scores.std():.4f}{nota}")
    log("  " + "─" * 50)
    log("  Justificación: Random Forest seleccionado por robustez,")
    log("  resistencia al sobreajuste y explicabilidad de variables.")

    log("\n[4/5] Ajustando hiperparámetros (GridSearchCV)...")
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
    }
    gs = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring="f1",
        n_jobs=-1,
    )
    gs.fit(X_tr, y_train)
    best = gs.best_estimator_
    log(f"  Mejores parámetros : {gs.best_params_}")
    log(f"  Mejor F1 en CV     : {gs.best_score_:.4f}")

    log("\n[5/5] Evaluando en conjunto de prueba...")
    y_pred = best.predict(X_te)
    y_prob = best.predict_proba(X_te)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    log("\n  " + "─" * 50)
    log(f"  Accuracy  : {acc:.4f}  — % total de predicciones correctas")
    log(f"  Precision : {prec:.4f}  — de los que predijo churn, % real")
    log(f"  Recall    : {rec:.4f}  — de los que hacen churn, % detectados")
    log(f"  F1-Score  : {f1:.4f}  — balance Precision/Recall")
    log(f"  ROC-AUC   : {auc:.4f}  — capacidad discriminativa global")

    log("\n  Reporte completo de clasificación:")
    for line in classification_report(
        y_test, y_pred, target_names=["Activo", "Churn"]
    ).split("\n"):
        log("    " + line)

    log("\n  Matriz de Confusión:")
    cm = confusion_matrix(y_test, y_pred)
    log(f"                   Pred Activo   Pred Churn")
    log(f"  Real Activo      {cm[0,0]:^12}  {cm[0,1]:^11}")
    log(f"  Real Churn       {cm[1,0]:^12}  {cm[1,1]:^11}")

    log("\n  Importancia de Variables (Top 8):")
    fi = pd.Series(best.feature_importances_, index=FEATURES).sort_values(
        ascending=False
    )
    for feat, imp in fi.head(8).items():
        bar = "█" * int(imp * 80)
        log(f"    {NAMES_ES[feat]:<28}  {bar}  {imp:.4f}")

    arts = {
        "model": best,
        "scaler": scaler,
        "features": FEATURES,
        "le_sexo": le_sexo,
        "le_memb": le_memb,
        "le_metodo": le_metodo,
        "metrics": {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "auc": auc,
        },
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(arts, f)

    log(f"\n  ✓ Modelo guardado → {MODEL_PATH}")
    log("\n" + "=" * 56)
    log("  ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
    log("=" * 56)
    return arts


# ═══════════════════════════════════════════════════════════
# 4. INTERFAZ GRÁFICA — DISEÑO AMIGABLE
# ═══════════════════════════════════════════════════════════
class GymChurnApp(tk.Tk):

    C = {
        "bg": "#F1F5F9",
        "panel": "#FFFFFF",
        "panel2": "#F8FAFC",
        "sidebar": "#1E3A5F",
        "sidebarL": "#254875",
        "accent": "#2563EB",
        "accentH": "#1D4ED8",
        "green": "#15803D",
        "greenBg": "#DCFCE7",
        "greenBd": "#86EFAC",
        "red": "#DC2626",
        "redBg": "#FEE2E2",
        "redBd": "#FCA5A5",
        "yellow": "#B45309",
        "yellowBg": "#FEF3C7",
        "yellowBd": "#FCD34D",
        "purple": "#7C3AED",
        "text": "#0F172A",
        "textSub": "#475569",
        "muted": "#94A3B8",
        "border": "#E2E8F0",
        "white": "#FFFFFF",
    }

    def __init__(self):
        super().__init__()
        self.title("Predicción de Abandono de Socios — Aprendizaje Automático")
        self.geometry("1120x730")
        self.configure(bg=self.C["bg"])
        self.resizable(True, True)
        self.artifacts = None
        self._build_ui()

    # ── UI Principal ──────────────────────────────────────
    def _build_ui(self):
        C = self.C

        # ── Encabezado ────────────────────────────────────
        hdr = tk.Frame(self, bg=C["sidebar"], height=66)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        left_hdr = tk.Frame(hdr, bg=C["sidebar"])
        left_hdr.pack(side="left", padx=24, pady=0, fill="y")
        tk.Label(
            left_hdr,
            text="Predicción de Abandono de Socios en Gimnasios",
            font=("Segoe UI", 13, "bold"),
            bg=C["sidebar"],
            fg="#FFFFFF",
        ).pack(anchor="w", pady=(14, 0))
        tk.Label(
            left_hdr,
            text="Aprendizaje Automático Supervisado  •  Random Forest",
            font=("Segoe UI", 9),
            bg=C["sidebar"],
            fg="#93C5FD",
        ).pack(anchor="w")

        right_hdr = tk.Frame(hdr, bg=C["sidebar"])
        right_hdr.pack(side="right", padx=24, fill="y")
        tk.Label(
            right_hdr,
            text="Integrantes",
            font=("Segoe UI", 8, "bold"),
            bg=C["sidebar"],
            fg="#94A3B8",
        ).pack(anchor="e", pady=(12, 0))
        tk.Label(
            right_hdr,
            text="Rueda Segundo Fabiola",
            font=("Segoe UI", 9),
            bg=C["sidebar"],
            fg="#E2E8F0",
        ).pack(anchor="e")
        tk.Label(
            right_hdr,
            text="Santos Alejandre José Antonio",
            font=("Segoe UI", 9),
            bg=C["sidebar"],
            fg="#E2E8F0",
        ).pack(anchor="e")

        # ── Tabs ──────────────────────────────────────────
        style = ttk.Style(self)
        style.theme_use("default")
        style.configure("App.TNotebook", background=C["bg"], borderwidth=0)
        style.configure(
            "App.TNotebook.Tab",
            background=C["bg"],
            foreground=C["textSub"],
            font=("Segoe UI", 10, "bold"),
            padding=[22, 10],
        )
        style.map(
            "App.TNotebook.Tab",
            background=[("selected", C["white"])],
            foreground=[("selected", C["accent"])],
        )

        nb = ttk.Notebook(self, style="App.TNotebook")
        nb.pack(fill="both", expand=True)

        t1 = tk.Frame(nb, bg=C["bg"])
        t2 = tk.Frame(nb, bg=C["bg"])
        nb.add(t1, text="   🎓  Entrenamiento   ")
        nb.add(t2, text="   🔍  Predicción   ")

        self._build_train(t1)
        self._build_pred(t2)

    # ─────────────────────────────────────────────────────
    # PESTAÑA 1 — ENTRENAMIENTO
    # ─────────────────────────────────────────────────────
    def _build_train(self, parent):
        C = self.C
        outer = tk.Frame(parent, bg=C["bg"])
        outer.pack(fill="both", expand=True, padx=20, pady=16)

        # Tarjeta info + botón
        card_top = tk.Frame(
            outer, bg=C["white"], highlightthickness=1, highlightbackground=C["border"]
        )
        card_top.pack(fill="x", pady=(0, 14))

        info = tk.Frame(card_top, bg=C["white"])
        info.pack(side="left", padx=20, pady=14, fill="both")
        tk.Label(
            info,
            text="Entrenamiento del Modelo",
            font=("Segoe UI", 13, "bold"),
            bg=C["white"],
            fg=C["text"],
        ).pack(anchor="w")
        tk.Label(
            info,
            text="Genera el dataset de 100,000 socios, compara 5 algoritmos y ajusta los hiperparámetros del mejor modelo (Random Forest). El entrenamiento puede tomar varios minutos.",
            font=("Segoe UI", 9),
            bg=C["white"],
            fg=C["textSub"],
            wraplength=560,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        self.btn_train = tk.Button(
            card_top,
            text="  ▶   Iniciar Entrenamiento  ",
            command=self._start_train,
            font=("Segoe UI", 11, "bold"),
            bg=C["accent"],
            fg=C["white"],
            relief="flat",
            padx=18,
            pady=10,
            cursor="hand2",
            bd=0,
            activebackground=C["accentH"],
            activeforeground=C["white"],
        )
        self.btn_train.pack(side="right", padx=20, pady=14)

        # Tarjeta log
        card_log = tk.Frame(
            outer, bg=C["white"], highlightthickness=1, highlightbackground=C["border"]
        )
        card_log.pack(fill="both", expand=True)

        log_hdr = tk.Frame(card_log, bg=C["panel2"])
        log_hdr.pack(fill="x")
        tk.Label(
            log_hdr,
            text="📋  Registro de Ejecución",
            font=("Segoe UI", 10, "bold"),
            bg=C["panel2"],
            fg=C["text"],
        ).pack(side="left", padx=16, pady=9)
        self.lbl_status = tk.Label(
            log_hdr,
            text="En espera...",
            font=("Segoe UI", 9),
            bg=C["panel2"],
            fg=C["muted"],
        )
        self.lbl_status.pack(side="right", padx=16)
        tk.Frame(card_log, bg=C["border"], height=1).pack(fill="x")

        self.log_box = scrolledtext.ScrolledText(
            card_log,
            font=("Consolas", 10),
            bg="#F8FAFC",
            fg=C["text"],
            relief="flat",
            borderwidth=0,
            state="disabled",
            padx=16,
            pady=12,
            insertbackground=C["accent"],
        )
        self.log_box.pack(fill="both", expand=True)

        for tag, fg, bold in [
            ("ok", C["green"], False),
            ("title", C["accent"], True),
            ("metric", C["purple"], False),
            ("muted", C["textSub"], False),
            ("warn", C["red"], False),
        ]:
            self.log_box.tag_config(
                tag,
                foreground=fg,
                font=("Consolas", 10, "bold") if bold else ("Consolas", 10),
            )

        # Barra progreso
        prog = tk.Frame(outer, bg=C["bg"])
        prog.pack(fill="x", pady=(10, 0))
        sty = ttk.Style()
        sty.configure(
            "App.Horizontal.TProgressbar",
            troughcolor=C["border"],
            background=C["accent"],
            thickness=6,
        )
        self.bar = ttk.Progressbar(
            prog, style="App.Horizontal.TProgressbar", mode="indeterminate"
        )
        self.bar.pack(fill="x")

    def _log(self, msg):
        tag = "muted"
        if "✓" in msg or "COMPLETADO" in msg:
            tag = "ok"
        elif msg.startswith("=") or "─" in msg[:4] or msg.strip().startswith("["):
            tag = "title"
        elif any(k in msg for k in ["Accuracy", "Precision", "Recall", "F1", "AUC"]):
            tag = "metric"
        self.log_box.configure(state="normal")
        self.log_box.insert("end", msg + "\n", tag)
        self.log_box.see("end")
        self.log_box.configure(state="disabled")
        self.update_idletasks()

    def _start_train(self):
        self.btn_train.configure(state="disabled", text="  ⏳  Entrenando...")
        self.lbl_status.configure(text="Procesando...", fg=self.C["accent"])
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")
        self.bar.start(10)

        def run():
            try:
                arts = train_model(lambda m: self.after(0, self._log, m))
                self.artifacts = arts
                self.after(0, self._train_done, True)
            except Exception as e:
                self.after(0, self._log, f"ERROR: {e}")
                self.after(0, self._train_done, False)

        threading.Thread(target=run, daemon=True).start()

    def _train_done(self, ok=True):
        C = self.C
        self.bar.stop()
        self.btn_train.configure(state="normal", text="  ▶   Volver a Entrenar  ")
        if ok:
            self.lbl_status.configure(text="✓ Completado", fg=C["green"])
            self._log(
                "\n  ➜  Ve a la pestaña Predicción para clasificar nuevos socios."
            )
        else:
            self.lbl_status.configure(text="⚠ Error", fg=C["red"])

    # ─────────────────────────────────────────────────────
    # PESTAÑA 2 — PREDICCIÓN
    # ─────────────────────────────────────────────────────
    def _build_pred(self, parent):
        C = self.C

        outer = tk.Frame(parent, bg=C["bg"])
        outer.pack(fill="both", expand=True, padx=20, pady=16)

        # Columna izquierda (formulario) y derecha (resultado)
        left = tk.Frame(outer, bg=C["bg"])
        right = tk.Frame(outer, bg=C["bg"])
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        right.pack(side="right", fill="both", expand=True, padx=(8, 0))

        # ── FORMULARIO ────────────────────────────────────
        frm_card = tk.Frame(
            left, bg=C["white"], highlightthickness=1, highlightbackground=C["border"]
        )
        frm_card.pack(fill="both", expand=True)

        frm_hdr = tk.Frame(frm_card, bg=C["sidebar"])
        frm_hdr.pack(fill="x")
        tk.Label(
            frm_hdr,
            text="👤  Datos del Socio",
            font=("Segoe UI", 11, "bold"),
            bg=C["sidebar"],
            fg=C["white"],
        ).pack(side="left", padx=16, pady=10)

        # Canvas con scroll
        canvas = tk.Canvas(frm_card, bg=C["white"], highlightthickness=0)
        sb_v = ttk.Scrollbar(frm_card, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb_v.set)
        sb_v.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        inner = tk.Frame(canvas, bg=C["white"])
        canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        self.fields = {}

        ROWS = [
            ("Edad (años)", "edad", "spin", 18, 64, 35),
            ("Sexo", "sexo", "combo", ["Masculino", "Femenino"], None, 0),
            (
                "Tipo de Membresía",
                "tipo_membresia",
                "combo",
                ["Básica", "Estándar", "Premium"],
                None,
                0,
            ),
            ("Antigüedad (meses)", "antiguedad", "spin", 1, 60, 12),
            (
                "Duración del Contrato (meses)",
                "duracion",
                "combo",
                ["1", "3", "6", "12"],
                None,
                2,
            ),
            ("¿Referido por un Amigo?", "referido", "combo", ["No", "Sí"], None, 0),
            ("Costo Membresía ($)", "costo", "spin", 279, 820, 499),
            (
                "Método de Pago",
                "metodo_pago",
                "combo",
                ["Tarjeta", "Transferencia", "Efectivo", "Domiciliación"],
                None,
                0,
            ),
            ("Renovación Automática", "renovacion", "combo", ["No", "Sí"], None, 1),
            ("Asistencia Semanal (días/sem)", "frecuencia", "spin", 0, 6, 3),
            ("Días desde Última Visita", "dias_ultima", "spin", 1, 90, 20),
            ("Clases Grupales Asistidas", "clases_grupales", "spin", 0, 19, 5),
            ("Usa Entrenador Personal", "entrenador", "combo", ["No", "Sí"], None, 0),
            ("Pagos Atrasados", "pagos_atrasados", "combo", ["No", "Sí"], None, 0),
            ("Meses en Mora", "meses_mora", "spin", 0, 6, 0),
            ("Quejas Registradas", "quejas", "spin", 0, 10, 1),
            ("Nivel de Satisfacción (1-10)", "satisfaccion", "scale", 1.0, 10.0, 7.0),
        ]

        # Estilo combobox
        style2 = ttk.Style()
        style2.configure(
            "Form.TCombobox",
            fieldbackground=C["panel2"],
            background=C["panel2"],
            foreground=C["text"],
            selectbackground=C["accent"],
            selectforeground=C["white"],
        )

        for i, (label, key, wtype, a, b, default) in enumerate(ROWS):
            bg_row = C["white"] if i % 2 == 0 else C["panel2"]
            row = tk.Frame(inner, bg=bg_row)
            row.pack(fill="x")

            tk.Label(
                row,
                text=label,
                width=28,
                anchor="w",
                font=("Segoe UI", 9),
                bg=bg_row,
                fg=C["textSub"],
            ).pack(side="left", padx=14, pady=7)

            if wtype == "spin":
                var = tk.IntVar(value=default)
                sb = tk.Spinbox(
                    row,
                    from_=a,
                    to=b,
                    textvariable=var,
                    width=8,
                    font=("Segoe UI", 10),
                    bg=C["panel2"],
                    fg=C["text"],
                    buttonbackground=C["border"],
                    relief="flat",
                    insertbackground=C["accent"],
                )
                sb.pack(side="right", padx=14, pady=5)
                self.fields[key] = var

            elif wtype == "combo":
                var = tk.StringVar(value=a[default])
                cb = ttk.Combobox(
                    row,
                    textvariable=var,
                    values=a,
                    state="readonly",
                    width=14,
                    font=("Segoe UI", 10),
                    style="Form.TCombobox",
                )
                cb.pack(side="right", padx=14, pady=5)
                self.fields[key] = var

            elif wtype == "scale":
                var = tk.DoubleVar(value=default)
                val_lbl = tk.Label(
                    row,
                    text=f"{int(default)}",
                    width=3,
                    font=("Segoe UI", 10, "bold"),
                    bg=bg_row,
                    fg=C["accent"],
                )
                val_lbl.pack(side="right", padx=(0, 14))
                tk.Scale(
                    row,
                    from_=a,
                    to=b,
                    orient="horizontal",
                    variable=var,
                    resolution=1,
                    bg=bg_row,
                    fg=C["text"],
                    troughcolor=C["border"],
                    highlightthickness=0,
                    activebackground=C["accent"],
                    showvalue=False,
                    length=130,
                    command=lambda v, l=val_lbl: l.config(text=f"{int(float(v))}"),
                ).pack(side="right")
                self.fields[key] = var

        # Botón predecir
        btn_frame = tk.Frame(left, bg=C["bg"])
        btn_frame.pack(fill="x", pady=(10, 0))
        tk.Button(
            btn_frame,
            text="  ⚡   Predecir Riesgo de Abandono  ",
            command=self._predict,
            font=("Segoe UI", 11, "bold"),
            bg=C["accent"],
            fg=C["white"],
            relief="flat",
            padx=14,
            pady=11,
            cursor="hand2",
            bd=0,
            activebackground=C["accentH"],
            activeforeground=C["white"],
        ).pack(fill="x")

        # ── RESULTADO ────────────────────────────────────
        res_card = tk.Frame(
            right, bg=C["white"], highlightthickness=1, highlightbackground=C["border"]
        )
        res_card.pack(fill="both", expand=True)

        res_hdr = tk.Frame(res_card, bg=C["sidebar"])
        res_hdr.pack(fill="x")
        tk.Label(
            res_hdr,
            text="📊  Resultado del Análisis",
            font=("Segoe UI", 11, "bold"),
            bg=C["sidebar"],
            fg=C["white"],
        ).pack(side="left", padx=16, pady=10)

        # Frame de resultado dinámico (se reconstruye en cada predicción)
        self.res_body = tk.Frame(res_card, bg=C["white"])
        self.res_body.pack(fill="both", expand=True)

        # Placeholder inicial
        self._show_placeholder()

    def _clear_result(self):
        for w in self.res_body.winfo_children():
            w.destroy()

    def _show_placeholder(self):
        C = self.C
        self._clear_result()
        ph = tk.Frame(self.res_body, bg=C["white"])
        ph.pack(expand=True)
        tk.Label(ph, text="🏋️", font=("Segoe UI", 40), bg=C["white"]).pack(
            pady=(40, 10)
        )
        tk.Label(
            ph,
            text="Primero entrena el modelo",
            font=("Segoe UI", 12, "bold"),
            bg=C["white"],
            fg=C["text"],
        ).pack()
        tk.Label(
            ph,
            text="Ve a la pestaña Entrenamiento,\nluego completa los datos y presiona Predecir.",
            font=("Segoe UI", 9),
            bg=C["white"],
            fg=C["muted"],
            justify="center",
        ).pack(pady=(6, 0))

    def _show_result(
        self,
        pred,
        prob,
        pct,
        m,
        riegos,
        protec,
        nivel,
        icono,
        color_bg,
        color_bd,
        color_fg,
    ):
        C = self.C
        self._clear_result()

        # Scrollable resultado
        canvas = tk.Canvas(self.res_body, bg=C["white"], highlightthickness=0)
        sb = ttk.Scrollbar(self.res_body, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        body = tk.Frame(canvas, bg=C["white"])
        canvas.create_window((0, 0), window=body, anchor="nw")
        body.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        pad = {"padx": 20}

        # ── Bloque nivel de riesgo ────────────────────────
        risk_card = tk.Frame(
            body, bg=color_bg, highlightthickness=1, highlightbackground=color_bd
        )
        risk_card.pack(fill="x", padx=16, pady=(16, 8))

        top_r = tk.Frame(risk_card, bg=color_bg)
        top_r.pack(fill="x", padx=14, pady=(12, 4))
        tk.Label(
            top_r,
            text=f"{icono}  RIESGO {nivel}",
            font=("Segoe UI", 14, "bold"),
            bg=color_bg,
            fg=color_fg,
        ).pack(side="left")
        tk.Label(
            top_r,
            text=f"{pct:.1f}%",
            font=("Segoe UI", 22, "bold"),
            bg=color_bg,
            fg=color_fg,
        ).pack(side="right")

        # Barra de probabilidad
        bar_frame = tk.Frame(risk_card, bg=color_bg)
        bar_frame.pack(fill="x", padx=14, pady=(0, 6))
        bar_bg = tk.Frame(bar_frame, bg=C["border"], height=10)
        bar_bg.pack(fill="x")
        bar_bg.update_idletasks()
        fill_w = max(4, int(bar_bg.winfo_width() * prob))
        tk.Frame(bar_bg, bg=color_fg, height=10, width=fill_w).place(
            x=0, y=0, relwidth=prob
        )

        diag_text = (
            "El socio probablemente ABANDONARÁ"
            if pred == 1
            else "El socio probablemente CONTINUARÁ activo"
        )
        tk.Label(
            risk_card, text=diag_text, font=("Segoe UI", 9), bg=color_bg, fg=color_fg
        ).pack(anchor="w", padx=14, pady=(0, 10))

        # ── Métricas del modelo ───────────────────────────
        tk.Label(
            body,
            text="Métricas del Modelo",
            font=("Segoe UI", 10, "bold"),
            bg=C["white"],
            fg=C["text"],
        ).pack(anchor="w", padx=20, pady=(10, 4))

        met_grid = tk.Frame(body, bg=C["white"])
        met_grid.pack(fill="x", padx=16, pady=(0, 6))

        metrics_data = [
            ("Accuracy", f"{m['accuracy']:.1%}", "Exactitud global"),
            ("Precision", f"{m['precision']:.1%}", "Alertas correctas"),
            ("Recall", f"{m['recall']:.1%}", "Churns detectados"),
            ("F1-Score", f"{m['f1']:.1%}", "Balance P/R"),
            ("ROC-AUC", f"{m['auc']:.1%}", "Discriminación"),
        ]
        for col_i, (name, val, desc) in enumerate(metrics_data):
            mc = tk.Frame(
                met_grid,
                bg=C["panel2"],
                highlightthickness=1,
                highlightbackground=C["border"],
            )
            mc.grid(row=0, column=col_i, padx=3, pady=2, sticky="ew")
            met_grid.columnconfigure(col_i, weight=1)
            tk.Label(
                mc,
                text=val,
                font=("Segoe UI", 11, "bold"),
                bg=C["panel2"],
                fg=C["purple"],
            ).pack(pady=(7, 0))
            tk.Label(
                mc,
                text=name,
                font=("Segoe UI", 8, "bold"),
                bg=C["panel2"],
                fg=C["text"],
            ).pack()
            tk.Label(
                mc, text=desc, font=("Segoe UI", 7), bg=C["panel2"], fg=C["muted"]
            ).pack(pady=(0, 7))

        # ── Factores de riesgo ────────────────────────────
        sep = tk.Frame(body, bg=C["border"], height=1)
        sep.pack(fill="x", padx=16, pady=8)

        tk.Label(
            body,
            text="⬆  Factores que AUMENTAN el riesgo",
            font=("Segoe UI", 9, "bold"),
            bg=C["white"],
            fg=C["red"],
        ).pack(anchor="w", padx=20, pady=(0, 4))

        if riegos:
            for k, v in riegos:
                fr = tk.Frame(
                    body,
                    bg=C["redBg"],
                    highlightthickness=1,
                    highlightbackground=C["redBd"],
                )
                fr.pack(fill="x", padx=16, pady=2)
                tk.Label(
                    fr, text=f"  {k}", font=("Segoe UI", 9), bg=C["redBg"], fg=C["red"]
                ).pack(side="left", pady=5)
                bar_w = min(80, max(8, int(v * 120)))
                tk.Frame(fr, bg=C["red"], width=bar_w, height=6).pack(
                    side="right", padx=12, pady=9
                )
        else:
            tk.Label(
                body,
                text="  Ninguno destacado",
                font=("Segoe UI", 9),
                bg=C["white"],
                fg=C["muted"],
            ).pack(anchor="w", padx=20)

        tk.Label(
            body,
            text="⬇  Factores PROTECTORES",
            font=("Segoe UI", 9, "bold"),
            bg=C["white"],
            fg=C["green"],
        ).pack(anchor="w", padx=20, pady=(10, 4))

        if protec:
            for k, v in protec:
                fp = tk.Frame(
                    body,
                    bg=C["greenBg"],
                    highlightthickness=1,
                    highlightbackground=C["greenBd"],
                )
                fp.pack(fill="x", padx=16, pady=2)
                tk.Label(
                    fp,
                    text=f"  {k}",
                    font=("Segoe UI", 9),
                    bg=C["greenBg"],
                    fg=C["green"],
                ).pack(side="left", pady=5)
                bar_w = min(80, max(8, int(abs(v) * 120)))
                tk.Frame(fp, bg=C["green"], width=bar_w, height=6).pack(
                    side="right", padx=12, pady=9
                )
        else:
            tk.Label(
                body,
                text="  Ninguno destacado",
                font=("Segoe UI", 9),
                bg=C["white"],
                fg=C["muted"],
            ).pack(anchor="w", padx=20)

        # Espacio inferior
        tk.Frame(body, bg=C["white"], height=16).pack()

    # ─────────────────────────────────────────────────────
    # LÓGICA DE PREDICCIÓN
    # ─────────────────────────────────────────────────────
    def _predict(self):
        if self.artifacts is None:
            if os.path.exists(MODEL_PATH):
                with open(MODEL_PATH, "rb") as f:
                    self.artifacts = pickle.load(f)
            else:
                messagebox.showwarning(
                    "Modelo no disponible",
                    "Primero entrena el modelo en la pestaña Entrenamiento.",
                )
                return

        try:
            edad = int(self.fields["edad"].get())
            sexo = 1 if self.fields["sexo"].get() == "Masculino" else 0
            memb_str = self.fields["tipo_membresia"].get()
            memb = {"Básica": 0, "Estándar": 1, "Premium": 2}[memb_str]
            antiguedad = int(self.fields["antiguedad"].get())
            duracion = int(self.fields["duracion"].get())
            referido = 1 if self.fields["referido"].get() == "Sí" else 0
            costo = int(self.fields["costo"].get())
            metodo_str = self.fields["metodo_pago"].get()
            metodo = {
                "Domiciliación": 0,
                "Efectivo": 1,
                "Tarjeta": 2,
                "Transferencia": 3,
            }[metodo_str]
            renovacion = 1 if self.fields["renovacion"].get() == "Sí" else 0
            frecuencia = int(self.fields["frecuencia"].get())
            dias_ult = int(self.fields["dias_ultima"].get())
            clases = int(self.fields["clases_grupales"].get())
            entrenador = 1 if self.fields["entrenador"].get() == "Sí" else 0
            pagos_at = 1 if self.fields["pagos_atrasados"].get() == "Sí" else 0
            mora = int(self.fields["meses_mora"].get())
            quejas = int(self.fields["quejas"].get())
            satisf = int(self.fields["satisfaccion"].get())
        except Exception as e:
            messagebox.showerror("Error de entrada", str(e))
            return

        arts = self.artifacts
        X_new = np.array(
            [
                [
                    edad,
                    sexo,
                    memb,
                    antiguedad,
                    duracion,
                    referido,
                    costo,
                    metodo,
                    renovacion,
                    frecuencia,
                    dias_ult,
                    clases,
                    entrenador,
                    pagos_at,
                    mora,
                    quejas,
                    satisf,
                ]
            ]
        )
        X_sc = arts["scaler"].transform(X_new)
        pred = arts["model"].predict(X_sc)[0]
        prob = arts["model"].predict_proba(X_sc)[0][1]
        pct = prob * 100
        m = arts["metrics"]
        C = self.C

        if pct < 35:
            nivel, icono = "BAJO", "✅"
            color_bg, color_bd, color_fg = C["greenBg"], C["greenBd"], C["green"]
        elif pct < 60:
            nivel, icono = "MEDIO", "⚠️"
            color_bg, color_bd, color_fg = C["yellowBg"], C["yellowBd"], C["yellow"]
        else:
            nivel, icono = "ALTO", "🚨"
            color_bg, color_bd, color_fg = C["redBg"], C["redBd"], C["red"]

        contrib = {
            "Asistencia semanal": -0.80 * frecuencia,
            "Días sin visitar": 0.50 * dias_ult / 10,
            "Meses en mora": 0.90 * mora,
            "Pagos atrasados": 0.60 * pagos_at,
            "Satisfacción": -0.70 * satisf / 10,
            "Quejas registradas": 0.35 * quejas / 10,
            "Renovación automática": -0.40 * renovacion,
            "Referido por amigo": -0.30 * referido,
            "Entrenador personal": -0.25 * entrenador,
            "Membresía Premium": -0.30 * (1 if memb == 2 else 0),
        }
        riegos = sorted(
            [(k, v) for k, v in contrib.items() if v > 0], key=lambda x: -x[1]
        )[:4]
        protec = sorted(
            [(k, v) for k, v in contrib.items() if v < 0], key=lambda x: x[1]
        )[:4]

        self._show_result(
            pred,
            prob,
            pct,
            m,
            riegos,
            protec,
            nivel,
            icono,
            color_bg,
            color_bd,
            color_fg,
        )


# ═══════════════════════════════════════════════════════════
# PUNTO DE ENTRADA
# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = GymChurnApp()
    app.mainloop()
