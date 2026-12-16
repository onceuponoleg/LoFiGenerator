# Архитектура LoFi Forge v2

Проект построен без тяжёлых сборщиков фронтенда (0 зависимостей Node.js) и с чётким разделением на модули, чтобы ядро одинаково легко работало на Windows (веб или `.exe`), Linux и Raspberry Pi.

---

## Структура каталогов

```text
LoFiGenerator/
├── app.py                     # Тонкая точка входа FastAPI (~22 строки)
├── launcher.py                # Настольный лаунчер Windows (трей, авто-браузер, авто-синтез assets)
├── pyproject.toml             # Конфиг pytest и ruff
├── requirements.txt           # Минимум зависимостей для запуска (runtime)
├── requirements-dev.txt       # Тесты, линтер, edge-tts и сборка установщика
│
├── api/                       # HTTP-роутеры FastAPI
│   ├── studio.py              # /api/generate, /api/stem/{id}/{name}, /api/download/{id}
│   ├── dj.py                  # /api/dj/{start,state,settings,next,audio,save}
│   └── system.py              # /api/assets, /api/voice/{list,cue_id}
│
├── engine/                    # Ядро генерации и обработки звука (Python + NumPy/SciPy)
│   ├── paths.py               # Единый реестр путей (dev + PyInstaller --onedir) и поиск FFmpeg
│   ├── schema.py              # Pydantic-схема Blueprint, Curves, Markers, MixLevels
│   ├── sys_voice.py           # Системные голосовые уведомления (браузер / ALSA / PipeWire)
│   ├── fx_chain.py            # Обратно-совместимый фасад над engine/fx/
│   ├── composer/              # Алгоритмический композитор (12 настроений, гармония, грув, мелодия)
│   │   ├── models.py          # NoteEvent, DrumEvent, SectionBlock, Composition
│   │   ├── moods.py           # Декларативные палитры 12 настроений и аккордов
│   │   ├── patterns.py        # Голосоведение, свинг, аккомпанемент, бас, тема, ударные
│   │   └── engine.py          # Главная сборка композиции по Blueprint
│   ├── renderer/              # Мультисемплер и синтез-фоллбэк
│   │   ├── models.py          # Профили громкости, фильтрация organic/auto/chiptune
│   │   ├── samples.py         # Кэш банков нот, выбор паков и ударных, inspect_assets()
│   │   ├── synth.py           # Встроенные фоллбэк-инструменты и ударные
│   │   └── render.py          # Рендер 5 базовых стемов (chords, pad, bass, lead, drums)
│   ├── fx/                    # Сведение, атмосфера и lo-fi мастеринг
│   │   ├── dsp.py             # RBJ-фильтры, сайдчейн, стерео-реверб, tape wow/flutter, лимитер
│   │   ├── ambience.py        # Сцены атмосферы, микро-фоли, винил, lo-fi vox
│   │   ├── transitions.py     # Reverse swells, tape stops, mute drops
│   │   └── master.py          # Автобаланс 7 стемов, prepare_mix_stems(), mix_and_master()
│   └── dj/                    # Бесконечный поток Авто-DJ
│       ├── models.py          # DJSettings, DJTrack, кольцо Auto Drift, профили BPM
│       ├── arrangements.py    # 6 контрастных архетипов кривых и маркеров
│       └── queue.py           # Фоновый воркер пререндера (current + next), история, favorites
│
├── static/                    # Фронтенд на нативных ES-модулях (без бандлеров и window.*)
│   ├── index.html
│   ├── css/                   # tokens, base, dj, studio, fx_rack, responsive -> main.css
│   └── js/
│       ├── main.js            # Точка входа: темы, вкладки DJ / Студия, перенос Blueprint
│       ├── api.js             # Единый слой HTTP-вызовов к /api/*
│       ├── utils.js           # Форматирование времени, косинусная интерполяция, сетка тактов
│       ├── studio/            # state.js, stem_mixer.js, curve_editor.js, studio_ui.js
│       ├── dj/                # dual_deck.js, sys_voice.js, dj_ui.js
│       ├── fx/                # fx_defs.js, auto_dj.js, fx_rack.js (Web Audio SP-404 Live FX)
│       └── visuals/           # engine.js, scenes.js (12 процедурных Canvas-сцен)
│
├── tools/                     # CLI-утилиты и сборка
│   ├── synth/                 # Модульный генератор DSP v2 (drums, instruments, ambience, foley, vox)
│   ├── prep/                  # Конвейер подготовки живых семплов из raw_samples/
│   ├── gen_synth_assets.py    # CLI-вход генератора DSP v2
│   ├── prep_assets.py         # CLI-вход конвейера живых семплов
│   ├── gen_sys_voice.py       # Генератор системных радио-уведомлений
│   ├── make_favicon.py        # Генератор иконок приложения
│   └── build_installer.ps1    # Автосборка Windows-установщика одной командой
│
├── installer/
│   ├── LoFiForge.spec         # Конфиг PyInstaller (--onedir)
│   └── LoFiForge.iss          # Сценарий Inno Setup 6
└── tests/
    └── test_smoke.py          # Автотесты ядра, синтезатора, DJ и API
```

---

## Поток данных (аудио-конвейер)

1. **Вход (`Blueprint`):** параметры настроения, BPM, длины, `sound_pack` (`organic`/`auto`/`chiptune`), 4 кривых и маркеров приходят из Студии (`/api/generate`) или планировщика DJ (`DJEngine._choose_next_blueprint`).
2. **Композиция (`engine.composer.compose`):** генерирует секции, прогрессии 7/9/11 аккордов, свинговый грув, бас, сквозную мелодию, точки переходов, фоли и vox.
3. **Рендер (`engine.renderer.render`):** отбирает подходящие мультисемплы и ударные с учётом `sound_pack` (отсекая или выбирая префикс `chip_`) и сводит 5 сухих стемов.
4. **Мастеринг (`engine.fx.prepare_mix_stems` / `mix_and_master`):** добавляет атмосферу, винил, vox, сайдчейн от бочки, динамический фильтр по кривой `depth`, автобалансирует 7 стемов и собирает финальный мастер с мягким bus-glue и лимитером.
5. **Воспроизведение и Live FX (`static/js/`):**
   * В **DJ** двухдековый `DualDeckPlayer` плавно сводит готовые WAV-треки, прогоняет звук через `LoFiFXRack` (под управлением музыкального авто-дирижёра `auto_dj.js` и ручных пэдов) и передаёт спектр в `LoFiVisualEngine`.
   * В **Студии** `StudioStemMixer` синхронно воспроизводит 7 стемов с живым микшером и стойкой `LoFiFXRack` (в Ручном режиме); при скачивании WAV/MP3 сервер сводит стемы с текущими уровнями микшера и встроенным `ffmpeg`.
