# Подготовка звуковых ассетов (LoFi Forge)

Репозиторий не хранит тяжёлые и лицензионно-ограниченные WAV-файлы. Есть два способа наполнить движок звуками: полностью автономный синтез (работает сразу после клонирования) или подключение своих живых семплов.

## Вариант А — Полный автономный синтез (рекомендуется для быстрого старта)

Скрипт `tools/gen_synth_assets.py` за ~10–15 секунд генерирует полную библиотеку под все 12 настроений:
* **Ударные:** 22 one-shot семпла (`kick`, `snare`, `hat`, `perc`) от мягких джазовых щёток до пыльного бум-бэпа.
* **Инструменты:** 11 мультисемпловых паков (`felt_piano`, `rhodes`, `guitar`, `bass` — по 2–3 разнохарактерных пака в каждой категории).
* **Атмосферы:** 16 бесшовных стерео-лупов (по 2 сцены на `rain`, `cafe`, `forest`, `city`, `sea`, `fire`, `wind`, `vinyl`).
* **Фоли-детали:** 26 коротких one-shot событий (кассетная дека, игла винила, кружки, страницы, гром, японский сигнал станции, сова, колокольчик ветра).
* **Lo-Fi Vox:** 20 коротких винтажных кино-фраз (EN / JA / FR) через `edge-tts` с радио-фильтром.

Базовый запуск (заполнит только пустые папки, не трогая ваши живые семплы):

```bash
python tools/gen_synth_assets.py
```

Полезные флаги:

```bash
# Полная пересборка всей синтетической библиотеки с нуля
python tools/gen_synth_assets.py --force

# Собрать только выбранные группы (drums, instruments, ambience, foley, vox)
python tools/gen_synth_assets.py --only instruments,foley --force

# Сборка без интернета / без edge-tts (пропустить генерацию vox)
python tools/gen_synth_assets.py --no-tts

# Сборка в отдельную папку для теста
python tools/gen_synth_assets.py --out assets_synth --force
```

## Вариант Б — Живые студийные семплы (опционально)

Положите скачанные CC0 / Decent Sampler / SFZ исходники в `raw_samples/` и прогоните `tools/prep_assets.py`:

| Группа | Куда класть исходники | Команда сборки | Где брать легально |
| :--- | :--- | :--- | :--- |
| Ударные | `raw_samples/drums/{kick,snare,hat,perc}/` | `python tools/prep_assets.py drums --clear` | Freesound (CC0) |
| Инструменты | `raw_samples/instruments/{felt_piano,rhodes,guitar,bass}/<имя_пака>/` | `python tools/prep_assets.py instruments --clear` | Pianobook (Decent Sampler), FreePats (SFZ) |
| Фоны (лупы) | `raw_samples/ambience/{rain,cafe,forest,city,sea,fire,wind,vinyl}/` | `python tools/prep_assets.py ambience --clear` | Freesound (CC0), 20–180 сек |
| Детали (фоли) | `raw_samples/foley/{cassette,vinyl,cafe,rain,city,fire,forest,sea}/` | `python tools/prep_assets.py foley --clear` | Freesound (CC0), короткие звуки до 5 сек |
| Lo-Fi голос | `raw_samples/vox/` (или авто-генерация) | `python tools/prep_assets.py vox --clear` | `edge-tts` или свои записи |

После генерации или сборки просто запускайте сервер:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```