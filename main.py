import cv2
import os
import time
from datetime import datetime
from ultralytics import YOLO
from utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)

# ------------------ CONFIGURAÇÕES ------------------
CAMERA_ID = 0
CONFIDENCE = 0.60
POST_EVENT_SECONDS = 10
OUTPUT_DIR = "output"
MODEL_NAME = "yolo11n.pt"
DETECT_EVERY_N_FRAMES = 3       # roda detecção a cada N frames (economiza CPU)
TARGET_FPS = 20.0               # fps "alvo" do vídeo gravado (velocidade real de reprodução)
MAX_DUPLICATED_FRAMES = 5       # limite de frames repetidos em caso de travamento pontual
RESIZE_WIDTH = 640              # largura usada só na inferência (None = sem redimensionar)
MAX_RECONNECT_ATTEMPTS = 30     # nº de tentativas antes de desistir de vez
RECONNECT_DELAY_SECONDS = 10    # intervalo entre tentativas de reconexão

os.makedirs(OUTPUT_DIR, exist_ok=True)


def resize_for_inference(frame):
    if RESIZE_WIDTH is None:
        return frame
    h, w = frame.shape[:2]
    if w <= RESIZE_WIDTH:
        return frame
    scale = RESIZE_WIDTH / w
    return cv2.resize(frame, (RESIZE_WIDTH, int(h * scale)))


def reconnect_camera(camera_id, max_attempts=MAX_RECONNECT_ATTEMPTS, delay=RECONNECT_DELAY_SECONDS):
    """Tenta reabrir a câmera algumas vezes, com um intervalo entre tentativas.
    Situações comuns que causam essa falha: tela travada (Win+L), PC em
    suspensão, ou o cabo USB da câmera sendo desconectado momentaneamente.
    Retorna a nova câmera aberta em caso de sucesso, ou None se esgotar
    todas as tentativas."""
    for tentativa in range(1, max_attempts + 1):
        logger.warning(
            f"Tentando reconectar a câmera ({tentativa}/{max_attempts})..."
        )
        time.sleep(delay)

        camera = cv2.VideoCapture(camera_id)
        if camera.isOpened():
            success, _ = camera.read()
            if success:
                logger.info(f"Câmera reconectada na tentativa {tentativa}.")
                return camera
        camera.release()

    logger.error("Não foi possível reconectar a câmera. Encerrando.")
    return None


def warm_up_model(model, camera):
    """Roda uma inferência 'de mentira' logo no início só para forçar o
    carregamento dos pesos/backend antes do loop principal começar, evitando
    que esse custo apareça como uma trava no meio da gravação."""
    logger.info("Inicializando modelo (aquecimento)...")
    success, frame = camera.read()
    if success:
        model(resize_for_inference(frame), classes=[0], conf=CONFIDENCE, verbose=False)


def main():
    setup_logging()

    logger.info("Carregando modelo YOLO...")
    model = YOLO(MODEL_NAME)

    camera = cv2.VideoCapture(CAMERA_ID)
    if not camera.isOpened():
        raise RuntimeError("Não foi possível abrir a webcam.")

    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))

    warm_up_model(model, camera)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    frame_interval = 1.0 / TARGET_FPS

    recording = False
    person_last_seen = None
    video_writer = None
    last_write_time = None
    frame_count = 0
    person_detected = False

    logger.info("Vigia iniciado. Pressione 'q' para sair.")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                logger.warning("Falha ao capturar frame da webcam.")

                # Se havia uma gravação em andamento, encerra o arquivo
                # corretamente antes de tentar reconectar, para não deixar
                # um .mp4 corrompido/incompleto.
                if video_writer is not None:
                    video_writer.release()
                    video_writer = None
                    recording = False
                    person_last_seen = None
                    logger.info("Evento encerrado (câmera desconectada).")

                camera.release()
                camera = reconnect_camera(CAMERA_ID)

                if camera is None:
                    break

                # Reaquece o modelo com a câmera nova antes de continuar,
                # já que a primeira inferência após reconectar também pode
                # sofrer um pequeno atraso de inicialização.
                warm_up_model(model, camera)
                continue

            frame_count += 1

            # Detecção só a cada N frames (economiza CPU)
            if frame_count % DETECT_EVERY_N_FRAMES == 0:
                infer_frame = resize_for_inference(frame)
                results = model(infer_frame, classes=[0], conf=CONFIDENCE, verbose=False)
                person_detected = any(
                    result.boxes is not None and len(result.boxes) > 0
                    for result in results
                )

            now = time.time()

            # ---------------- PESSOA DETECTADA ----------------
            if person_detected:
                person_last_seen = now

                if not recording:
                    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    filename = os.path.join(OUTPUT_DIR, f"evento_{timestamp}.mp4")
                    video_writer = cv2.VideoWriter(filename, fourcc, TARGET_FPS, (width, height))
                    recording = True
                    last_write_time = None  # reinicia o pacing para essa nova gravação
                    logger.info(f"Pessoa detectada! Gravando: {filename}")

            # ---------------- GRAVAÇÃO (pacing por tempo real) ----------------
            if recording:
                if last_write_time is None:
                    video_writer.write(frame)
                    last_write_time = now
                else:
                    elapsed = now - last_write_time
                    frames_to_write = max(1, round(elapsed / frame_interval))
                    frames_to_write = min(frames_to_write, MAX_DUPLICATED_FRAMES)
                    for _ in range(frames_to_write):
                        video_writer.write(frame)
                    last_write_time = now

                if person_last_seen is not None and now - person_last_seen >= POST_EVENT_SECONDS:
                    video_writer.release()
                    video_writer = None
                    recording = False
                    person_last_seen = None
                    logger.info("Evento encerrado.")

            # ---------------- PREVIEW ----------------
            display = frame.copy()
            status = "GRAVANDO" if recording else "VIGIANDO"
            cv2.putText(
                display, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 0, 255) if recording else (0, 255, 0), 2
            )
            cv2.imshow("Vigia", display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        if video_writer is not None:
            video_writer.release()
        camera.release()
        cv2.destroyAllWindows()
        logger.info("Vigia encerrado.")


if __name__ == "__main__":
    main()