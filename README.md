# MediaPipe Hand Tracking — Web

Трекинг рук в браузере на **MediaPipe Tasks Vision** (`HandLandmarker`): palm-detection + 21 ландмарк на руку, One Euro-сглаживание, предсказание движения. Всё работает **локально** — модель и WASM-рантайм лежат в репозитории, интернет не нужен.

## Структура

```
├── index.html            # страница приложения (старт-панель: камера, разрешение, GPU/CPU, сглаживание)
├── style.css             # стили (камера на весь экран, HUD)
├── app.js                # вся логика: инференс, сглаживание, UI
├── server.py             # статический сервер с правильными MIME для .wasm/.task
└── vendor/               # ⚙️ рантайм MediaPipe (не редактировать)
    ├── vision_bundle.js  #   JS-API (@mediapipe/tasks-vision 0.10.14)
    ├── wasm/             #   WASM-рантайм инференса
    └── models/           #   hand_landmarker.task (float16, ~7.8 MB)
```

## Запуск

Камера в браузере работает только в безопасном контексте (HTTPS или localhost), поэтому нужен статический сервер:

```bash
cd mediapipe-hand-tracking-web
python3 server.py            # правильный MIME для .wasm — быстрая загрузка
# открой http://localhost:8000 → «▶ Запустить»
```

Обычный `python3 -m http.server` тоже подойдёт, но wasm будет грузиться заметно дольше (без стриминг-компиляции). Любой другой сервер — главное, отдавай `.wasm` как `application/wasm`.

## Как навайбкодить свой сайт на его основе

Модель — обычный JS-API. Минимальный интеграционный скелет:

```js
import { FilesetResolver, HandLandmarker } from "./vendor/vision_bundle.js";

const files = await FilesetResolver.forVisionTasks("./vendor/wasm");
const landmarker = await HandLandmarker.createFromOptions(files, {
  baseOptions: {
    modelAssetPath: "./vendor/models/hand_landmarker.task",
    delegate: "GPU",            // при отсутствии WebGL → "CPU"
  },
  runningMode: "VIDEO",
  numHands: 2,
});

// в цикле кадров (requestVideoFrameCallback или rAF):
const res = landmarker.detectForVideo(video, performance.now());
// res.landmarks: [[{x,y,z} × 21] на руку] — нормированные координаты 0..1
```

Полученные точки рисуй на canvas поверх видео или сразу отдавай в свою логику (жесты, игры, управление). В `app.js` готовый боевой пример: One Euro-фильтр (63 фильтра на руку), компенсация задержки инференса, удержание позы при потере руки — можно копировать частями.

### Что где искать в app.js

- Инициализация модели — поиск по `createFromOptions`
- Цикл инференса — `detectForVideo`, обрабатывается только актуальный кадр (rVFC)
- Сглаживание/предсказание — классы One Euro и predict по скорости
- Отрисовка руки — `drawOverlay` / `buildDisplayHands`

## Лицензии и источники

- Рантайм: [@mediapipe/tasks-vision](https://www.npmjs.com/package/@mediapipe/tasks-vision) (Apache-2.0)
- Модель: [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe) (Apache-2.0)
