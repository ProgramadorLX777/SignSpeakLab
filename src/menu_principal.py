import signal
import tkinter as tk
from tkinter import messagebox
import subprocess
import sys
import os
import time

# =========================================================
# CONFIGURACIÓN BASE
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

procesos = []

# =========================================================
# LIMPIAR CONSOLA
# =========================================================

def limpiar_consola():
    os.system("cls" if os.name == "nt" else "clear")

# =========================================================
# CERRAR PROCESOS
# =========================================================

def cerrar_procesos():

    global procesos

    for p in procesos:

        try:

            if p.poll() is None:

                p.terminate()

                p.wait(timeout=2)

        except:
            pass

    procesos.clear()

# =========================================================
# ESTADO VISUAL
# =========================================================

def actualizar_estado(
    texto,
    color="#00ff88"
):

    estado_label.config(
        text=f"Estado: {texto}",
        fg=color
    )

    root.update_idletasks()

# =========================================================
# CONFIRMACIÓN
# =========================================================

def confirmar_accion(nombre_accion):

    return messagebox.askyesno(

        "Confirmar Acción",

        f"Se seleccionó:\n\n"
        f"{nombre_accion}\n\n"
        f"¿Seguro que desea continuar?"
    )

# =========================================================
# EJECUTAR SCRIPT
# =========================================================

def ejecutar(
    script,
    nombre_accion
):

    limpiar_consola()

    # =====================================================
    # DOBLE CONFIRMACIÓN
    # =====================================================

    confirmar = confirmar_accion(nombre_accion)

    if not confirmar:

        actualizar_estado(
            "Acción cancelada",
            "#ffaa00"
        )

        return

    actualizar_estado(
        f"Iniciando {nombre_accion}...",
        "#00ffff"
    )

    print("[/] Limpiando procesos anteriores...")

    cerrar_procesos()

    print("⚙ Preparando sistema...")

    time.sleep(1)

    ruta = os.path.join(BASE_DIR, script)

    # =====================================================
    # EJECUTAR PROCESO
    # =====================================================

    proceso = subprocess.Popen(
        [sys.executable, ruta]
    )

    procesos.append(proceso)

    actualizar_estado(
        f"{nombre_accion} ejecutándose",
        "#00ff88"
    )

# =========================================================
# CERRAR SISTEMA
# =========================================================

def al_cerrar():

    print("[!] Cerrando sistema...")

    actualizar_estado(
        "Cerrando sistema...",
        "#ff4444"
    )

    cerrar_procesos()

    root.destroy()

# =========================================================
# TOOLTIP
# =========================================================

class ToolTip:

    def __init__(self, widget, text):

        self.widget = widget
        self.text = text
        self.tooltip = None

        widget.bind("<Enter>", self.show_tooltip)
        widget.bind("<Leave>", self.hide_tooltip)

    def show_tooltip(self, event=None):

        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + 40

        self.tooltip = tk.Toplevel(self.widget)

        self.tooltip.wm_overrideredirect(True)

        self.tooltip.geometry(f"+{x}+{y}")

        label = tk.Label(

            self.tooltip,

            text=self.text,

            background="#333333",

            foreground="white",

            relief="solid",

            borderwidth=1,

            font=("Arial", 9),

            padx=8,

            pady=4
        )

        label.pack()

    def hide_tooltip(self, event=None):

        if self.tooltip:

            self.tooltip.destroy()

            self.tooltip = None

# =========================================================
# VENTANA PRINCIPAL
# =========================================================

root = tk.Tk()

root.title("SeñasChileLSCh Beta Lab")

# =========================================================
# TAMAÑO VENTANA
# =========================================================

ancho_ventana = 700
alto_ventana = 500

ancho_pantalla = root.winfo_screenwidth()
alto_pantalla = root.winfo_screenheight()

x = int((ancho_pantalla / 2) - (ancho_ventana / 2))
y = int((alto_pantalla / 2) - (alto_ventana / 2))

root.geometry(
    f"{ancho_ventana}x{alto_ventana}+{x}+{y}"
)

root.configure(bg="#1e1e1e")

# =========================================================
# TÍTULO
# =========================================================

titulo = tk.Label(

    root,

    text="SeñasChile (LSCh)",

    font=("Arial", 18, "bold"),

    fg="white",

    bg="#1e1e1e"
)

titulo.pack(pady=(20, 5))

# =========================================================
# SUBTÍTULO
# =========================================================

subtitulo = tk.Label(

    root,

    text="Sistema Experimental de Reconocimiento de Señas",

    font=("Arial", 10),

    fg="#aaaaaa",

    bg="#1e1e1e"
)

subtitulo.pack(pady=(0, 15))

# =========================================================
# CONTENEDOR BOTONES
# =========================================================

contenedor_botones = tk.Frame(
    root,
    bg="#1e1e1e"
)

contenedor_botones.pack(
    padx=15,
    pady=10,
    fill="both",
    expand=True
)

# =========================================================
# COLUMNAS EXPANDIBLES
# =========================================================

contenedor_botones.grid_columnconfigure(
    0,
    weight=1
)

contenedor_botones.grid_columnconfigure(
    1,
    weight=1
)

def crear_boton(

    texto,
    descripcion,
    script,
    color,
    fila,
    columna
):

    # =====================================================
    # FRAME
    # =====================================================

    frame = tk.Frame(

        contenedor_botones,

        bg="#2a2a2a",

        bd=1,

        relief="solid"
    )

    frame.grid(

        row=fila,

        column=columna,

        padx=8,

        pady=8,

        sticky="nsew"
    )

    # =====================================================
    # BOTÓN
    # =====================================================

    btn = tk.Button(

        frame,

        text=texto,

        font=("Arial", 11, "bold"),

        bg=color,

        fg="white",

        activebackground=color,

        activeforeground="white",

        relief="flat",

        height=1,

        pady=10,

        cursor="hand2",

        command=lambda: ejecutar(
            script,
            texto
        )
    )

    btn.pack(
        fill="x",
        padx=10,
        pady=(10, 5)
    )

    # =====================================================
    # DESCRIPCIÓN COMPACTA
    # =====================================================

    desc = tk.Label(

        frame,

        text=descripcion,

        font=("Arial", 8),

        fg="#bbbbbb",

        bg="#2a2a2a",

        wraplength=250,

        justify="left"
    )

    desc.pack(
        padx=10,
        pady=(0, 10),
        anchor="w"
    )

# =========================================================
# BOTONES
# =========================================================

crear_boton(

    "🎥 Grabador",

    "Captura nuevas secuencias de señas "
    ,

    "grabador_auto_cnn_lstm.py",

    "#0078d7",

    0,

    0
)

crear_boton(

    "🧠 Entrenador",

    "Entrena el modelo de reconocimiento "
    "de señas.",

    "entrenador_cnn_lstm_bimanual.py",

    "#d97706",

    0,

    1
)

crear_boton(

    "✋ Reconocedor",

    "Reconocimiento en tiempo real "
    "de señas chilenas.",

    "reconocedor_traductor.py",

    "#059669",

    1,

    0
)

crear_boton(

    "👁 Visualizador",

    "Visualización de landmarks "
    "y seguimiento de manos.",

    "others/visualizacion_manos.py",

    "#7c3aed",

    1,

    1
)

crear_boton(

    "📊 Evaluador",

    "Evalúa precisión y desempeño "
    "del modelo.",

    "others/evaluacion_modelo.py",

    "#dc2626",

    2,

    0
)

crear_boton(

    "📦 Backup",

    "Genera respaldo de modelos "
    ,

    "others/backup_modelo.py",

    "#444444",

    2,

    1
)

# =========================================================
# ESTADO DEL SISTEMA
# =========================================================

estado_label = tk.Label(

    root,

    text="Estado: Sistema listo",

    font=("Arial", 11, "bold"),

    fg="#00ff88",

    bg="#1e1e1e"
)

estado_label.pack(
    pady=10
)

# =========================================================
# FOOTER
# =========================================================

footer = tk.Label(

    root,

    text="SeñasChile LSCh Beta Lab v0.1",

    font=("Arial", 8),

    fg="#666666",

    bg="#1e1e1e"
)

footer.pack(
    side="bottom",
    pady=8
)

# =========================================================
# EVENTOS
# =========================================================

root.protocol(
    "WM_DELETE_WINDOW",
    al_cerrar
)

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    signal.signal(
        signal.SIGINT,
        signal.SIG_DFL
    )

    limpiar_consola()

    print("Iniciando SeñasChileLSCh Beta Lab...")
    print("✅ Sistema listo\n")

    root.mainloop()