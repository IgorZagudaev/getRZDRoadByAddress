#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скрипт для получения дорог РЖД относительно адресов из JSON файлов.

Возможности:
1. Парсинг JSON файлов вида:
   [
     {"Номер": "...", "Адрес": "..."},
     ...
   ]
2. Подключение к LLM на выбор: Ollama (локально) или Cloud.ru (облачная LLM, OpenAI-совместимый API).
3. Отправка запроса по каждому объекту: получить "Дороги РЖД относительно передаваемого адреса".
4. Кеширование результатов (один и тот же адрес не запрашивается повторно) + таймаут между запросами.
5. Формирование выходного JSON: как входящий, но только с дорогой РЖД.

Примеры запуска:

  # Ollama (по умолчанию http://localhost:11434)
  python rzd_roads_parser.py --input-dir ./data --output ./result.json \
      --provider ollama --model llama3 --delay 1.0

  # Cloud.ru (OpenAI-совместимый endpoint)
  export CLOUD_RU_API_KEY="ваш_ключ"
  python rzd_roads_parser.py --input-dir ./data --output ./result.json \
      --provider cloudru --model GigaChat-Max --delay 2.0 \
      --api-base https://ai.cloud.ru/v1 --api-key $CLOUD_RU_API_KEY

Зависимости: requests (pip install requests)
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path


try:
    import requests
except ImportError:
    print("Не найден модуль 'requests'. Установите его: pip install requests")
    sys.exit(1)


DEFAULT_PROMPT_TEMPLATE = (
    "Ты — эксперт по географии и железнодорожной инфраструктуре России. "
    "Для указанного ниже адреса определи ближайшие/относящиеся к нему дороги (линии) РЖД "
    "(названия железнодорожных линий/станций РЖД, если возможно — в виде списка через запятую). "
    "Если дорог РЖД рядом нет или определить невозможно, ответь exactly строкой 'Не найдено'. "
    "Ответь ТОЛЬКО названием(ями) дороги(дорог) РЖД без пояснений и предисловий.\n\n"
    "Адрес: {address}"
)


# ----------------------------------------------------------------------------
# Утилиты
# ----------------------------------------------------------------------------

def normalize_address(address: str) -> str:
    """Нормализация адреса для ключа кеша: регистр, лишние пробелы и т.п."""
    if not isinstance(address, str):
        return ""
    addr = address.strip().lower()
    addr = re.sub(r"\s+", " ", addr)
    return addr


def address_key(address: str) -> str:
    """Стабильный ключ (sha1) для нормализованного адреса."""
    return hashlib.sha1(normalize_address(address).encode("utf-8")).hexdigest()


def load_cache(cache_path: Path) -> dict:
    """Загрузка кеша из JSON файла."""
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARN] Не удалось загрузить кеш '{cache_path}': {e}. Начинаем с пустого кеша.")
    return {}


def save_cache(cache_path: Path, cache: dict) -> None:
    """Сохранение кеша в JSON файл."""
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, cache_path)


def find_json_files(input_dir: Path) -> list:
    """Поиск всех *.json файлов во входной директории (рекурсивно)."""
    files = sorted([p for p in input_dir.rglob("*.json") if p.is_file()])
    return files


def load_objects(files: list) -> list:
    """
    Загрузка объектов из списка JSON файлов.
    Возвращает список словарей вида {"Номер": ..., "Адрес": ...}.
    Дубликаты (по Номер+Адрес) не удаляем — сохраняем структуру исходников,
    но кешируем обращения по адресу.
    """
    objects = []
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARN] Пропущен файл '{fp}': {e}")
            continue

        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            print(f"[WARN] Пропущен файл '{fp}': ожидался список объектов")
            continue

        count = 0
        for item in data:
            if isinstance(item, dict) and "Адрес" in item:
                objects.append({
                    "Номер": item.get("Номер", ""),
                    "Адрес": item.get("Адрес", ""),
                    "_source": str(fp),
                })
                count += 1
        print(f"[INFO] Файл '{fp.name}': загружено объектов: {count}")
    return objects


# ----------------------------------------------------------------------------
# Клиенты LLM
# ----------------------------------------------------------------------------

class BaseLLMClient:
    def ask(self, prompt: str) -> str:
        raise NotImplementedError


class OllamaClient(BaseLLMClient):
    """Клиент локального Ollama (API /api/generate)."""

    def __init__(self, model: str, api_base: str = "http://localhost:11434",
                 timeout: int = 120):
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout

    def ask(self, prompt: str) -> str:
        url = f"{self.api_base}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }
        resp = requests.post(url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return (data.get("response") or "").strip()


class CloudRuClient(BaseLLMClient):
    """
    Клиент облачной LLM Cloud.ru (OpenAI-совместимый chat/completions API).
    По умолчанию используется эндпоинт https://ai.cloud.ru/api/llm/v1/chat/completions
    (можно переопределить через --api-base, тогда /chat/completions добавляется автоматически).
    """

    def __init__(self, model: str, api_key: str,
                 api_base: str = "https://ai.cloud.ru/api/llm/v1",
                 timeout: int = 120):
        self.model = model
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout

    def ask(self, prompt: str) -> str:
        url = self.api_base
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        try:
            return (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError) as e:
            raise RuntimeError(f"Неожиданный формат ответа Cloud.ru: {data}") from e


def build_client(args) -> BaseLLMClient:
    if args.provider == "ollama":
        return OllamaClient(model=args.model, api_base=args.api_base, timeout=args.request_timeout)
    elif args.provider == "cloudru":
        api_key = args.api_key or os.environ.get("CLOUD_RU_API_KEY") or os.environ.get("SBERBOX_API_KEY")
        if not api_key:
            print("[ERROR] Для провайдера cloudru требуется API-ключ: "
                  "--api-key или переменная окружения CLOUD_RU_API_KEY")
            sys.exit(2)
        return CloudRuClient(model=args.model, api_key=api_key,
                             api_base=args.api_base, timeout=args.request_timeout)
    else:
        print(f"[ERROR] Неизвестный провайдер: {args.provider}")
        sys.exit(2)


# ----------------------------------------------------------------------------
# Основная логика
# ----------------------------------------------------------------------------

def clean_answer(text: str) -> str:
    """Минимальная очистка ответа LLM: убираем кавычки, переносы, маркеры списков."""
    if not text:
        return "Не найдено"
    t = text.strip().strip('"').strip("'").strip()
    t = re.sub(r"^[-*\u2022\d.)\]]+\s*", "", t)  # убрать маркер списка в начале
    t = re.sub(r"\s*\n\s*", ", ", t)             # переводы строк -> запятая
    t = t.strip(" ,;.")
    return t if t else "Не найдено"


def query_llm_with_retry(client: BaseLLMClient, prompt: str, retries: int,
                         retry_delay: float) -> str:
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            answer = client.ask(prompt)
            return clean_answer(answer)
        except Exception as e:
            last_err = e
            print(f"  [WARN] Попытка {attempt}/{retries} не удалась: {e}")
            if attempt < retries:
                time.sleep(retry_delay)
    raise RuntimeError(f"Все {retries} попыток запроса к LLM исчерпаны: {last_err}")


def process(objects: list, client: BaseLLMClient, cache: dict, cache_path: Path,
            prompt_template: str, delay: float, retries: int, retry_delay: float,
            no_cache_write: bool) -> tuple:
    results = []
    stats = {"cache_hits": 0, "llm_queries": 0, "errors": 0}

    total = len(objects)
    for idx, obj in enumerate(objects, start=1):
        address = obj.get("Адрес", "")
        out_obj = {"Номер": obj.get("Номер", ""), "Адрес": address}

        if not address:
            out_obj["ДорогаРЖД"] = "Не указан адрес"
            results.append(out_obj)
            continue

        key = address_key(address)
        if key in cache:
            out_obj["ДорогаРЖД"] = cache[key]["result"]
            stats["cache_hits"] += 1
            print(f"[{idx}/{total}] (кеш) {address} -> {out_obj['ДорогаРЖД']}")
            results.append(out_obj)
            continue

        prompt = prompt_template.format(address=address)
        print(f"[{idx}/{total}] Запрос к LLM: {address}")
        try:
            answer = query_llm_with_retry(client, prompt, retries, retry_delay)
            stats["llm_queries"] += 1
            out_obj["ДорогаРЖД"] = answer
            if not no_cache_write:
                cache[key] = {"address": address, "result": answer,
                              "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
                save_cache(cache_path, cache)
        except Exception as e:
            stats["errors"] += 1
            out_obj["ДорогаРЖД"] = f"Ошибка: {e}"
            print(f"  [ERROR] {address}: {e}")

        results.append(out_obj)

        # Таймаут между запросами (не после последнего и не при попадании в кеш)
        if delay > 0 and idx < total:
            time.sleep(delay)

    return results, stats


def main():
    parser = argparse.ArgumentParser(
        description="Получение дорог РЖД относительно адресов из JSON через LLM (Ollama / Cloud.ru)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", required=True,
                        help="Директория с входными JSON файлами")
    parser.add_argument("--output", default="result_rzd.json",
                        help="Выходной JSON файл")
    parser.add_argument("--provider", choices=["ollama", "cloudru"], default="ollama",
                        help="Провайдер LLM: ollama или cloudru (Cloud.ru)")
    parser.add_argument("--model", default=None,
                        help="Модель LLM (для ollama, напр. llama3; для cloudru, напр. GigaChat-Max)")
    parser.add_argument("--api-base", default=None,
                        help="Базовый URL API. По умолчанию: ollama=http://localhost:11434, "
                             "cloudru=https://ai.cloud.ru/api/llm/v1")
    parser.add_argument("--api-key", default=None,
                        help="API-ключ для Cloud.ru (или переменная окружения CLOUD_RU_API_KEY)")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Таймаут (пауза) в секундах между запросами к LLM")
    parser.add_argument("--request-timeout", type=int, default=120,
                        help="Таймаут одного HTTP-запроса к LLM, секунд")
    parser.add_argument("--retries", type=int, default=3,
                        help="Количество попыток при ошибке запроса")
    parser.add_argument("--retry-delay", type=float, default=5.0,
                        help="Пауза между повторными попытками, секунд")
    parser.add_argument("--cache-file", default="rzd_cache.json",
                        help="Файл кеша ответов LLM")
    parser.add_argument("--no-cache-write", action="store_true",
                        help="Не сохранять новые ответы в кеш")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT_TEMPLATE,
                        help="Шаблон промпта, плейсхолдер {address}")

    args = parser.parse_args()

    # Значения по умолчанию для провайдера
    if args.api_base is None:
        args.api_base = ("http://localhost:11434" if args.provider == "ollama"
                         else "https://ai.cloud.ru/api/llm/v1")
    if args.model is None:
        args.model = "llama3" if args.provider == "ollama" else "GigaChat-Max"

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        print(f"[ERROR] Входная директория не найдена: {input_dir}")
        sys.exit(1)

    files = find_json_files(input_dir)
    if not files:
        print(f"[ERROR] В директории '{input_dir}' не найдено JSON файлов")
        sys.exit(1)
    print(f"[INFO] Найдено JSON файлов: {len(files)}")

    objects = load_objects(files)
    if not objects:
        print("[ERROR] Не найдено ни одного объекта с полем 'Адрес'")
        sys.exit(1)
    uniq_addrs = len({normalize_address(o["Адрес"]) for o in objects})
    print(f"[INFO] Всего объектов: {len(objects)}, уникальных адресов: {uniq_addrs}")

    cache_path = Path(args.cache_file)
    cache = load_cache(cache_path)
    print(f"[INFO] Записей в кеше: {len(cache)}")

    client = build_client(args)
    print(f"[INFO] Провайдер: {args.provider}, модель: {args.model}, "
          f"endpoint: {args.api_base}, пауза между запросами: {args.delay} c")

    results, stats = process(
        objects=objects,
        client=client,
        cache=cache,
        cache_path=cache_path,
        prompt_template=args.prompt,
        delay=args.delay,
        retries=args.retries,
        retry_delay=args.retry_delay,
        no_cache_write=args.no_cache_write,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True) if output_path.parent != Path("") else None
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n[SUMMARY]")
    print(f"  Объектов обработано : {len(results)}")
    print(f"  Попаданий в кеш     : {stats['cache_hits']}")
    print(f"  Запросов к LLM      : {stats['llm_queries']}")
    print(f"  Ошибок              : {stats['errors']}")
    print(f"  Результат сохранен  : {output_path.resolve()}")


if __name__ == "__main__":
    main()
