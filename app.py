from pathlib import Path
import shutil
import logging

import cv2
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import time 
from analyzer import process_video


# Настройка журнала событий и ошибок
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Путь к папке проекта
BASE_DIR = Path(__file__).resolve().parent

# Папки с исходными видео и готовыми клипами
UPLOAD_DIR = BASE_DIR / "uploads"
CLIPS_DIR = BASE_DIR / "clips"

UPLOAD_DIR.mkdir(exist_ok=True)
CLIPS_DIR.mkdir(exist_ok=True)

# Создание приложения
app = FastAPI(title="Ниш-клиппер")

templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)

# Подключение CSS и готовых клипов
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)
app.mount(
    "/clips",
    StaticFiles(directory=str(CLIPS_DIR)),
    name="clips",
)

ALLOWED_EXTENSIONS = {
    ".mp4", ".avi", ".mkv", ".mov", ".webm"
}


# Отображение главной страницы
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "message": None,
            "filename": None,
            "video_info": None,
            "clips": [],
        },
    )


# Загрузка видео и запуск анализа
@app.post("/upload", response_class=HTMLResponse)
async def upload_video(
    request: Request,
    video: UploadFile = File(...),
):
    filename = Path(video.filename or "").name
    extension = Path(filename).suffix.lower()

    # Проверяем формат файла
    if not filename or extension not in ALLOWED_EXTENSIONS:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "message": "Ошибка: выбери видео MP4, AVI, MKV, MOV или WEBM.",
                "filename": None,
                "video_info": None,
                "clips": [],
            },
            status_code=400,
        )

    file_path = UPLOAD_DIR / filename

    try:
        # Сохраняем загруженный файл
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

        logger.info("Видео загружено: %s", filename)

        # Считываем технические характеристики видео
        cap = cv2.VideoCapture(str(file_path))

        if not cap.isOpened():
            logger.error("OpenCV не смог открыть видео: %s", filename)
            return templates.TemplateResponse(
                request=request,
                name="index.html",
                context={
                    "message": "Файл загружен, но не удалось прочитать видео.",
                    "filename": filename,
                    "video_info": None,
                    "clips": [],
                },
                status_code=400,
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        # Рассчитываем длительность в секундах
        duration = frame_count / fps if fps > 0 else 0

        video_info = {
            "width": width,
            "height": height,
            "fps": round(fps, 2),
            "frame_count": frame_count,
            "duration": round(duration, 2),
        }

        logger.info("Характеристики видео: %s", video_info)

        # --- ЗАПУСК АНАЛИЗА ---
        start_time = time.perf_counter()
        logger.info("Запуск AI-анализа: %s", filename)

        saved_clips = process_video(
            str(file_path),
            str(CLIPS_DIR),
        )

        processing_time = time.perf_counter() - start_time

        if processing_time > 0 and video_info["duration"] > 0:
            speed_coefficient = video_info["duration"] / processing_time
        else:
            speed_coefficient = 0

        logger.info("Время обработки: %.2f сек.", processing_time)
        logger.info("Коэффициент скорости: %.2f", speed_coefficient)

        # Возвращаем успешный ответ
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "message": (
                    f"Анализ завершён. Создано клипов: {len(saved_clips)}. "
                    f"Время обработки: {processing_time:.2f} сек. "
                    f"Коэффициент скорости: {speed_coefficient:.2f}"
                ),
                "filename": filename,
                "video_info": video_info,
                "clips": saved_clips,
            },
        )

    except Exception:
        logger.exception("Ошибка обработки видео: %s", filename)

        # Возвращаем ответ с ошибкой
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "message": "Произошла ошибка при обработке видео. "
                           "Подробности есть в терминале VS Code.",
                "filename": filename,
                "video_info": None,
                "clips": [],
            },
            status_code=500,
        )

    finally:
        # Закрываем файл в любом случае (успех или ошибка)
        await video.close()