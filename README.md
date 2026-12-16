# MediaPipe Hand Tracking — Web

Трекинг рук в браузере на **MediaPipe Tasks Vision** (`HandLandmarker`): palm-detection + 21 ландмарк на руку, One Euro-сглаживание, предсказание движения. Всё работает **локально** — модель и WASM-рантайм лежат в репозитории, интернет не нужен.

## Структура

```
├── index.html            # страница приложения
├── style.css             # стили (камера на весь экран, HUD, панель настроек)
├── app.js                # вся логика: инференс, сглаживание, relay, UI
├── relay_server.py       # статика + relay трекинга между устройствами по LAN
└── vendor/               # ⚙️ рантайм MediaPipe (не редактировать)
    ├── vision_bundle.js  #   JS-API (@mediapipe/tasks-vision 0.10.14)
    ├── wasm/             #   WASM-рантайм инференса
    └── models/           #   hand_landmarker.task (float16, ~7.8 MB)
```

## Запуск

Камера в браузере работает только в безопасном контексте (HTTPS или localhost), поэтому нужен статический сервер:

```bash
cd mediapipe-site-repo
python3 relay_server.py 8000 http
# открой http://localhost:8000 → «▶ Камера» → покажи руку
```

Для телефона в той же Wi-Fi сети — HTTPS-режим (сертификат самоподписанный, браузер предупредит — прими):

```bash
python3 relay_server.py 8443 https   # нужны cert.pem/key.pem рядом
```

Или оба порта сразу: `python3 relay_server.py both`.
Любой другой сервер тоже подойдёт (`python3 -m http.server`), главное — правильный MIME для `.wasm` и `.task`.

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
- Relay между телефоном и ПК — режимы `phone` / `pc` в панели ⚙

## Две камеры (телефон + ПК)

Relay-сервер пересылает ландмарки между устройствами по LAN (`/relay/push` → `/relay/poll`): телефон в ⚙ → «Телефон — шлёт трекинг на ПК», ноутбук → «ПК — принимает с телефона». Руки с обоих устройств схлопываются по Left/Right — до 2 рук без дублей.

## Лицензии и источники

- Рантайм: [@mediapipe/tasks-vision](https://www.npmjs.com/package/@mediapipe/tasks-vision) (Apache-2.0)
- Модель: [MediaPipe Hand Landmarker](https://developers.google.com/mediapipe) (Apache-2.0)
