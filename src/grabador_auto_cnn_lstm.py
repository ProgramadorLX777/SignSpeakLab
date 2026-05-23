import cv2
import mediapipe as mp
import numpy as np
import os
import sys
import tkinter as tk
from tkinter import simpledialog

# =========================================
# CONFIGURACIÓN GENERAL
# =========================================

DATA_PATH = "data_cnn_lstm_bimano"

# Cantidad de secuencias NUEVAS por sesión
NUM_SECUENCIAS = 10

# Cantidad de frames por secuencia
NUM_FRAMES = 50

# Crear carpeta principal si no existe
os.makedirs(DATA_PATH, exist_ok=True)

# =========================================
# MEDIAPIPE
# =========================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# =========================================
# TKINTER
# =========================================

def pedir_nombre_sena():
    """
    Abre una ventana para ingresar
    el nombre de la seña.
    """

    root = tk.Tk()

    # Oculta la ventana vacía principal
    root.withdraw()

    nombre = simpledialog.askstring(
        "Nombre de la Seña",
        "Ingrese el nombre de la seña:"
    )

    root.destroy()

    return nombre

# =========================================
# EXTRACCIÓN DE MANOS
# =========================================

def extraer_manos(results):
    """
    Devuelve SIEMPRE dos manos:
    - mano izquierda
    - mano derecha

    Cada una con shape:
    (21, 3)

    Si una mano no existe:
    se rellena con ceros.

    Esto es MUY IMPORTANTE porque:
    todos los frames deben tener
    exactamente el mismo tamaño.

    Resultado final:
    42 landmarks x 3 coordenadas = 126 valores
    """

    mano_izq = np.zeros((21, 3))
    mano_der = np.zeros((21, 3))

    # Si detectó manos
    if results.multi_handedness and results.multi_hand_landmarks:

        for idx, hand_info in enumerate(results.multi_handedness):

            # Left / Right
            label = hand_info.classification[0].label

            # Landmarks de esa mano
            lm = results.multi_hand_landmarks[idx]

            # Convertimos a numpy
            puntos = np.array([
                [p.x, p.y, p.z]
                for p in lm.landmark
            ])

            # Guardamos según tipo de mano
            if label == "Left":
                mano_izq = puntos
            else:
                mano_der = puntos

    return mano_izq, mano_der

# =========================================
# GRABACIÓN DE SECUENCIA
# =========================================

def grabar_secuencia(
    nombre_clase,
    indice_real,
    numero_actual
):
    """
    nombre_clase:
        nombre de la seña

    indice_real:
        índice REAL del archivo
        ejemplo:
        seq_67.npy

    numero_actual:
        contador visual de la sesión
        ejemplo:
        3/10
    """

    # =====================================
    # APERTURA DE CÁMARA
    # =====================================

    cap = cv2.VideoCapture(0)

    # Carpeta de salida
    out_dir = os.path.join(DATA_PATH, nombre_clase)
    os.makedirs(out_dir, exist_ok=True)

    # Aquí guardaremos los 50 frames
    frames = []

    # =====================================
    # MODELO MEDIAPIPE
    # =====================================

    with mp_hands.Hands(
        model_complexity=1,
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        print(
            f"\nPreparando secuencia "
            f"{numero_actual}/{NUM_SECUENCIAS}"
        )

        # =====================================
        # PREPARACIÓN VISUAL
        # =====================================

        for _ in range(10):

            ret, frame = cap.read()

            if not ret:
                continue

            # Efecto espejo
            frame = cv2.flip(frame, 1)

            cv2.putText(
                frame,
                "Preparando grabacion...",
                (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "Grabando Secuencias...",
                frame
            )

            cv2.waitKey(30)

        # =====================================
        # CUENTA REGRESIVA
        # =====================================

        for t in [3, 2, 1]:

            ret, frame = cap.read()

            if not ret:
                continue

            frame = cv2.flip(frame, 1)

            cv2.putText(
                frame,
                str(t),
                (250, 250),
                cv2.FONT_HERSHEY_SIMPLEX,
                4,
                (0, 0, 255),
                6
            )

            cv2.imshow(
                "Grabando Secuencias...",
                frame
            )

            cv2.waitKey(1000)

        print("GRABANDO...\n")

        # =====================================
        # GRABACIÓN DE FRAMES
        # =====================================

        while len(frames) < NUM_FRAMES:

            ret, frame = cap.read()

            if not ret:
                continue

            # =====================================
            # VISUALIZACIÓN ESPEJO
            # =====================================

            frame_vis = cv2.flip(frame, 1)

            # =====================================
            # PROCESAMIENTO MEDIAPIPE
            # =====================================

            img_rgb = cv2.cvtColor(
                frame_vis,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(img_rgb)

            # =====================================
            # EXTRAER LANDMARKS
            # =====================================

            mano_izq, mano_der = extraer_manos(results)

            # =====================================
            # CREACIÓN VECTOR FINAL
            # =====================================

            """
            Shape final:
            (126,)

            Porque:
            42 landmarks x 3 coordenadas
            """

            frame_vec = np.concatenate(
                [
                    mano_izq.reshape(21, 3),
                    mano_der.reshape(21, 3)
                ],
                axis=0
            ).flatten()

            # Guardamos frame
            frames.append(frame_vec)

            # =====================================
            # DIBUJAR LANDMARKS
            # =====================================

            if results.multi_hand_landmarks:

                for hand_landmarks in results.multi_hand_landmarks:

                    mp_drawing.draw_landmarks(
                        frame_vis,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS,

                        mp_drawing.DrawingSpec(
                            color=(0, 255, 0),
                            thickness=2,
                            circle_radius=3
                        ),

                        mp_drawing.DrawingSpec(
                            color=(255, 0, 0),
                            thickness=2
                        )
                    )

            # =====================================
            # TEXTO EN PANTALLA
            # =====================================

            cv2.putText(
                frame_vis,

                f"Sec {numero_actual}/{NUM_SECUENCIAS} "
                f"- Frame {len(frames)}/{NUM_FRAMES}",

                (20, 40),

                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # Mostrar ventana
            cv2.imshow(
                "Grabando Secuencias...",
                frame_vis
            )

            # =====================================
            # TECLAS
            # =====================================

            key = cv2.waitKey(1) & 0xFF

            # ESC
            if key == 27:

                print(
                    "⛔ Grabación cancelada."
                )

                cap.release()
                cv2.destroyAllWindows()

                sys.exit(0)

    # =====================================
    # CERRAR RECURSOS
    # =====================================

    cap.release()
    cv2.destroyAllWindows()

    # =====================================
    # GUARDAR SECUENCIA
    # =====================================

    frames = np.array(frames)

    np.save(
        os.path.join(
            out_dir,
            f"seq_{indice_real}.npy"
        ),
        frames
    )

    print(
        f"✔ Secuencia guardada: "
        f"seq_{indice_real}.npy"
    )

# =========================================
# MAIN
# =========================================

if __name__ == "__main__":

    # =====================================
    # PEDIR NOMBRE DE LA SEÑA
    # =====================================

    clase = pedir_nombre_sena()

    # Si canceló ventana
    if not clase:

        print(
            "No se ingresó ninguna clase."
        )

        sys.exit(0)

    # =====================================
    # CREAR CARPETA DE LA CLASE
    # =====================================

    out_dir = os.path.join(
        DATA_PATH,
        clase
    )

    os.makedirs(out_dir, exist_ok=True)

    # =====================================
    # CONTAR SECUENCIAS EXISTENTES
    # =====================================

    existentes = [
        f for f in os.listdir(out_dir)
        if f.endswith(".npy")
    ]

    inicio = len(existentes)

    print(
        f"\nLa clase '{clase}' "
        f"ya tiene {inicio} secuencias."
    )

    print(
        f"Se grabarán "
        f"{NUM_SECUENCIAS} nuevas.\n"
    )

    # =====================================
    # GRABAR NUEVAS SECUENCIAS
    # =====================================

    for i in range(NUM_SECUENCIAS):

        # Índice REAL de almacenamiento
        indice_real = inicio + i

        # Contador visual humano
        numero_actual = i + 1

        grabar_secuencia(
            clase,
            indice_real,
            numero_actual
        )

    print(
        "\n✔ Todas las secuencias "
        "fueron grabadas."
    )