import signal
import tkinter as tk
import subprocess
import sys
import os
import time

# =========================
# RUTA BASE
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# =========================
# PROCESOS ACTIVOS
# =========================
procesos = []

# =========================
# LIMPIAR CONSOLA
# =========================
def limpiar_consola():
    os.system("cls" if os.name == "nt" else "clear")

# =========================
# CERRAR PROCESOS ACTIVOS
# =========================
def cerrar_procesos():
    global procesos

    for p in procesos:
        try:
            if p.poll() is None:  # sigue vivo
                p.terminate()
                p.wait(timeout=2)
        except:
            pass

    procesos.clear()

# =========================
# EJECUTAR SCRIPT
# =========================
def ejecutar(script):

    limpiar_consola()

    print("🧹 Limpiando procesos anteriores...")
    cerrar_procesos()

    print("⚙ Preparando sistema...")
    time.sleep(1)

    ruta = os.path.join(BASE_DIR, script)

    proceso = subprocess.Popen(
        [sys.executable, ruta]
    )

    procesos.append(proceso)

# =========================
# CERRAR TODO AL SALIR
# =========================
def al_cerrar():

    print("🛑 Cerrando sistema...")

    cerrar_procesos()

    root.destroy()

# =========================
# INTERFAZ
# =========================
root = tk.Tk()

root.title("SignSpeak Beta")

# Tamaño ventana
ancho_ventana = 400
alto_ventana = 400

# Tamaño pantalla
ancho_pantalla = root.winfo_screenwidth()
alto_pantalla = root.winfo_screenheight()

# Posición centrada
x = int((ancho_pantalla / 2) - (ancho_ventana / 2))
y = int((alto_pantalla / 2) - (alto_ventana / 2))

root.geometry(f"{ancho_ventana}x{alto_ventana}+{x}+{y}")

root.configure(bg="#1e1e1e")

titulo = tk.Label(
    root,
    text="SeñasChile (LSCh)",
    font=("Arial", 18, "bold"),
    fg="white",
    bg="#1e1e1e"
)

titulo.pack(pady=20)

btn_grabador = tk.Button(
    root,
    text="Grabador Automático",
    width=30,
    height=2,
    command=lambda: ejecutar("grabador_auto_cnn_lstm.py")
)
btn_grabador.pack(pady=5)

btn_entrenador = tk.Button(
    root,
    text="Entrenador Modelo",
    width=30,
    height=2,
    command=lambda: ejecutar("entrenador_cnn_lstm_bimanual.py")
)
btn_entrenador.pack(pady=5)

btn_reconocedor = tk.Button(
    root,
    text="Reconocedor + Traductor",
    width=30,
    height=2,
    command=lambda: ejecutar("reconocedor_traductor.py")
)
btn_reconocedor.pack(pady=5)

btn_visualizador = tk.Button(
    root,
    text="Visualizar Manos",
    width=30,
    height=2,
    command=lambda: ejecutar("others/visualizacion_manos.py")
)
btn_visualizador.pack(pady=5)

btn_evaluador = tk.Button(
    root,
    text="Evaluador de Modelo",
    width=30,
    height=2,
    command=lambda: ejecutar("others/evaluacion_modelo.py")
)
btn_evaluador.pack(pady=5)

btn_backup_modelo = tk.Button(
    root,
    text="Crear Backup Modelo",
    width=30,
    height=2,
    command=lambda: ejecutar("others/backup_modelo.py")
)
btn_backup_modelo.pack(pady=5)

# =========================
# EVENTOS
# =========================
root.protocol("WM_DELETE_WINDOW", al_cerrar)

if __name__ == "__main__":

    signal.signal(signal.SIGINT, signal.SIG_DFL)

    limpiar_consola()

    print("🚀 Iniciando SignSpeak Beta...")
    print("✅ Sistema listo\n")

    root.mainloop()