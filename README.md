# getRZDRoadByAddress
Скрипт парсинга и LLM

## Конфигурация

Параметры задаются в файле `config.json` (путь — через `--config`, отключить — `--no-config`).
Аргументы командной строки переопределяют конфиг.

Ключи config.json:
- input_dir — директория с входными JSON файлами
- output — выходной JSON файл
- provider — ollama | cloudru
- model, api_base, api_key — модель и endpoint (api_key также берётся из env CLOUD_RU_API_KEY)
- delay — пауза (таймаут) между запросами к LLM, сек
- request_timeout — таймаут одного HTTP-запроса к LLM, сек
- retries, retry_delay — ретраи и пауза между ними
- cache_file, no_cache_write — кеширование ответов
- prompt — свой шаблон промпта ({address})
- thinking — рассуждения (reasoning) для Ollama: false — отключить, true — включить, null — не управлять (в запрос добавляется поле "think"; требуется Ollama >= 0.4x и thinking-модель). Переопределяется флагами --thinking / --no-thinking
