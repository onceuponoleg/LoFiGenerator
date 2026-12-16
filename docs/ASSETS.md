# Звуковые ассеты LoFi Forge

Репозиторий не хранит бинарные WAV/MP3 файлы. Движок автоматически подхватывает всё, что лежит в папке `assets/`, и одинаково хорошо работает как с встроенным синтезатором **DSP v2**, так и с вашими живыми записями.

---

## Вариант А — Автономный синтез DSP v2 (рекомендуется для быстрого старта)

Скрипт `tools/gen_synth_assets.py` (пакет `tools/synth/`) полностью локально, без нейросетей и сторонних лицензий, синтезирует **542 откалиброванных WAV-файла** (44.1 кГц, 16-bit Stereo) за ~20 секунд:

* **Ударные (`assets/drums/` — 56 шт.):** 40 органических/lo-fi ударов (модальный синтез мембран Бесселя, снейр с полотенцем, бронзовые хэты, щелчки пальцев) + **16 ретро-ударных** с префиксом `chip_` (NES/GameBoy/SNES).
* **Инструменты (`assets/instruments/` — 22 пака, 432 ноты, шаг 2 полутона):**
  * `felt_piano/`: `felt_intimate`, `upright_muted`, `upright_dusty`, `grand_soft_room`, `tape_piano_lofi`, `chip_snes_piano`
  * `rhodes/`: `rhodes_mk1_warm`, `rhodes_muted_pillow`, `wurlitzer_200a`, `wurlitzer_muted`, `dream_celesta_ep`, `chip_lofi_ep`
  * `guitar/`: `nylon_finger`, `nylon_muted`, `jazz_hollowbody`, `jazz_palm_muted`, `kalimba_vibe`, `chip_arp_pluck`
  * `bass/`: `upright_wood`, `pbass_foam_muted`, `jazz_flatwound`, `chip_triangle_sub`
* **Фоновые сцены (`assets/ambience/` — 24 бесшовных 16с лупа):** по 3 варианта на `rain`, `cafe`, `forest`, `city`, `sea`, `wind`, `fire`, `vinyl`.
* **Фоли (`assets/foley/` — 30 one-shot деталей):** кассетные щелчки, игла винила, кружки, далёкий гром, треск углей, птицы, поезд.

### Команды генерации

```powershell
# Полная автономная база без интернета (542 файла)
python tools/gen_synth_assets.py --force --no-vox

# То же самое + 20 винтажных голосовых фраз EN/JA/FR (нужен pip install edge-tts)
python tools/gen_synth_assets.py --force

# Пересобрать только одну группу (drums / instruments / ambience / foley / vox)
python tools/gen_synth_assets.py --only drums --force

# Опциональные системные радио-уведомления для режима DJ (assets/sys_voice/)
python tools/gen_sys_voice.py --lang en
```

> **Правило префикса `chip_`:** любые папки инструментов и файлы ударных, чьё имя начинается на `chip_`, автоматически изолируются от режима **Органика (Lo-Fi)** и включаются только в режимах **8-Bit / Retro** или **Авто (+8-bit в Cyber / Tokyo)**.

---

## Вариант Б — Живые студийные семплы (`tools/prep_assets.py`)

Если вы хотите заменить часть или всю базу на реальные записи, сложите исходники (WAV, FLAC, OGG, AIFF, MP3, M4A) в `raw_samples/` и прогоните конвейер подготовки `tools/prep_assets.py` (пакет `tools/prep/`).

| Группа | Куда класть исходники | Команда сборки | Где брать легально (безопасно для YouTube) |
| :--- | :--- | :--- | :--- |
| **Ударные** | `raw_samples/drums/{kick,snare,hat,perc}/` | `python tools/prep_assets.py drums --clear` | [Freesound.org](https://freesound.org) — фильтр **License: CC0** |
| **Инструменты** | `raw_samples/instruments/{felt_piano,rhodes,guitar,bass}/<имя_пака>/` | `python tools/prep_assets.py instruments --clear` | [Pianobook](https://www.pianobook.co.uk) (формат *Decent Sampler* — открытая папка WAV), [FreePats](https://freepats.zenvoid.org) (архивы *SFZ*) |
| **Фоновые лупы** | `raw_samples/ambience/{rain,cafe,forest,city,sea,fire,wind,vinyl}/` | `python tools/prep_assets.py ambience --clear` | Freesound (**CC0**) или запись на диктофон (20–180 сек) |
| **Фоли-детали** | `raw_samples/foley/{cassette,vinyl,cafe,rain,city,fire,forest,sea}/` | `python tools/prep_assets.py foley --clear` | Freesound (**CC0**, фильтр длительности **0–5 сек**) |
| **Lo-Fi голос** | `raw_samples/vox/{night,tokyo,cozy,dreamy}/` | `python tools/prep_assets.py vox --clear` | Свои записи (с `--no-tts`) или `edge-tts` |

### Что делает `prep_assets.py` автоматически
* Режет длинные записи ударных на отдельные one-shot удары и выравнивает громкость.
* У инструментов распознаёт высоту нот (по имени файла или встроенным YIN-тюнером), калибрует октаву, отсеивает шумы педалей и оставляет равномерный мультисемпл с шагом 2 полутона.
* У фонов выбирает самый ровный участок без всплесков и склеивает бесшовный стерео-луп с равноэнергетическим кроссфейдом.

### Важно по лицензиям при публикации
Не добавляйте скачанные чужие библиотеки (особенно с Pianobook) в публичный Git-репозиторий — их лицензия разрешает использовать звук в ваших треках, но запрещает распространять исходные WAV. Папки `raw_samples/` и `assets/` уже закрыты в `.gitignore`.
