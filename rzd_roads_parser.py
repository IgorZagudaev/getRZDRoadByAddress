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

Параметры берутся из конфигурационного файла (config.json по умолчанию,
путь можно задать через --config). Любую настройку можно переопределить
аргументом командной строки.

Примеры запуска:

  # Все параметры из config.json
  python rzd_roads_parser.py

  # Другой конфиг + переопределение отдельных параметров
  python rzd_roads_parser.py --config my_config.json --delay 2.0 --provider cloudru

  # Без конфига — только аргументами командной строки
  python rzd_roads_parser.py --no-config --input-dir ./data --output ./result.json \
      --provider ollama --model llama3 --delay 1.0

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


# Города, по которым можно агрегировать запросы: если в адресе встречается
# название города, в LLM отправляется только "г.<Город>", и кеш ищется/пишется
# по этому же значению (результат одинаков для всех адресов внутри города).
DEFAULT_CITY_AGGREGATION = [
    "Москва",
    "Новосибирск",
    "Челябинск",
    "Хабаровск",
    "Пермь",
    "Краснодар",
    "Самара",
    "Екатеринбург",
    "Курск",
]


def build_city_matcher(cities: list):
    """
    Компилирует список городов в регулярку для поиска слова в адресе
    (без учёта регистра; совпадение должно быть целым словом, чтобы,
    например, "Московская" не считалась за "Москва").
    Возвращает скомпилированное re.Pattern или None, если список пуст.
    """
    if not cities:
        return None
    escaped = sorted((re.escape(str(c).strip()) for c in cities if str(c).strip()),
                     key=len, reverse=True)
    if not escaped:
        return None
    pattern = r"(?<![А-Яа-яЁёA-Za-z0-9])(?:%s)(?![А-Яа-яЁёA-Za-z0-9])" % "|".join(escaped)
    return re.compile(pattern, re.IGNORECASE | re.UNICODE)


def aggregate_address(address: str, city_pattern) -> str:
    """
    Если включена агрегация по городам и в адресе найдено название города —
    возвращаем "г.<Город>" (иначе — исходный адрес без изменений).
    """
    if city_pattern is None or not isinstance(address, str):
        return address
    m = city_pattern.search(address)
    if m:
        return f"г.{m.group(0)}"
    return address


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
                 timeout: int = 120, thinking=None):
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.timeout = timeout
        # thinking: None (не управлять), True (включить), False (отключить рассуждения)
        self.thinking = thinking

    def ask(self, prompt: str) -> str:
        url = f"{self.api_base}/api/generate"
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.1},
        }
        if self.thinking is not None:
            # Отключение/включение рассуждений (thinking) поддерживается
            # в новых версиях Ollama (top-level поле "think").
            payload["think"] = bool(self.thinking)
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


def build_client(cfg: dict) -> BaseLLMClient:
    """Создание клиента LLM из словаря конфигурации."""
    provider = cfg["provider"]
    if provider == "ollama":
        return OllamaClient(model=cfg["model"], api_base=cfg["api_base"],
                            timeout=int(cfg["request_timeout"]),
                            thinking=cfg.get("thinking"))
    elif provider == "cloudru":
        api_key = cfg.get("api_key") or os.environ.get("CLOUD_RU_API_KEY") or os.environ.get("SBERBOX_API_KEY")
        if not api_key:
            print("[ERROR] Для провайдера cloudru требуется API-ключ: "
                  "'api_key' в конфиге, --api-key или переменная окружения CLOUD_RU_API_KEY")
            sys.exit(2)
        return CloudRuClient(model=cfg["model"], api_key=api_key,
                             api_base=cfg["api_base"], timeout=int(cfg["request_timeout"]))
    else:
        print(f"[ERROR] Неизвестный провайдер: {provider}")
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
            no_cache_write: bool, city_pattern=None) -> tuple:
    results = []
    stats = {"cache_hits": 0, "llm_queries": 0, "errors": 0, "aggregated": 0}

    total = len(objects)
    for idx, obj in enumerate(objects, start=1):
        address = obj.get("Адрес", "")
        out_obj = {"Номер": obj.get("Номер", ""), "Адрес": address}

        if not address:
            out_obj["ДорогаРЖД"] = "Не указан адрес"
            results.append(out_obj)
            continue

        # Агрегация по городам: если включена и город найден — запрашиваем и
        # кешируем по "г.<Город>", в LLM уходит тоже сокращённый адрес.
        query_address = aggregate_address(address, city_pattern)
        if query_address != address:
            stats["aggregated"] += 1

        key = address_key(query_address)
        if key in cache:
            out_obj["ДорогаРЖД"] = cache[key]["result"]
            stats["cache_hits"] += 1
            tag = f" (агрегация -> {query_address})" if query_address != address else ""
            print(f"[{idx}/{total}] (кеш) {address}{tag} -> {out_obj['ДорогаРЖД']}")
            results.append(out_obj)
            continue

        prompt = prompt_template.format(address=query_address)
        tag = f" (агрегация -> {query_address})" if query_address != address else ""
        print(f"[{idx}/{total}] Запрос к LLM: {query_address}{tag}")
        try:
            answer = query_llm_with_retry(client, prompt, retries, retry_delay)
            stats["llm_queries"] += 1
            out_obj["ДорогаРЖД"] = answer
            if not no_cache_write:
                cache[key] = {"address": query_address, "result": answer,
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


DEFAULT_CONFIG = {
    "input_dir": None,                # обязательный (если не задан в конфиге — нужен --input-dir)
    "output": "result_rzd.json",      # выходной JSON файл
    "provider": "ollama",             # ollama | cloudru
    "model": None,                    # по умолчанию: llama3 / GigaChat-Max
    "api_base": None,                 # по умолчанию зависит от провайдера
    "api_key": None,                  # для cloudru (можно через env CLOUD_RU_API_KEY)
    "delay": 1.0,                     # пауза (таймаут) между запросами к LLM, секунд
    "request_timeout": 120,           # таймаут одного HTTP-запроса к LLM, секунд
    "retries": 3,                     # количество попыток при ошибке запроса
    "retry_delay": 5.0,               # пауза между повторными попытками, секунд
    "cache_file": "rzd_cache.json",   # файл кеша ответов LLM
    "no_cache_write": False,          # не сохранять новые ответы в кеш
    "prompt": None,                   # свой шаблон промпта (плейсхолдер {address})
    "thinking": None,                 # ollama: false — отключить рассуждения, true — включить, null — не управлять
    "city_aggregation_enabled": False,          # сокращать адреса-миллионники до "г.<Город>" (экономия запросов)
    "city_aggregation_list": DEFAULT_CITY_AGGREGATION,  # список городов для сокращения
}


def load_config(args) -> dict:
    """
    Загрузка конфигурации: значения по умолчанию -> config.json -> аргументы CLI.
    Аргументы командной строки имеют приоритет над конфигом.
    """
    cfg = dict(DEFAULT_CONFIG)

    if not args.no_config:
        cfg_path = Path(args.config)
        if cfg_path.exists():
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    user_cfg = json.load(f)
                if not isinstance(user_cfg, dict):
                    print(f"[ERROR] Конфиг '{cfg_path}' должен быть JSON-объектом")
                    sys.exit(1)
                unknown = set(user_cfg) - set(DEFAULT_CONFIG)
                if unknown:
                    print(f"[WARN] Неизвестные ключи в конфиге (игнорируются): {sorted(unknown)}")
                for k, v in user_cfg.items():
                    if k in DEFAULT_CONFIG:
                        cfg[k] = v
                print(f"[INFO] Загружен конфиг: {cfg_path.resolve()}")
            except json.JSONDecodeError as e:
                print(f"[ERROR] Не удалось разобрать конфиг '{cfg_path}': {e}")
                sys.exit(1)
            except OSError as e:
                print(f"[ERROR] Не удалось прочитать конфиг '{cfg_path}': {e}")
                sys.exit(1)
        elif args.config != "config.json":
            print(f"[ERROR] Конфигурационный файл не найден: {cfg_path}")
            sys.exit(1)
        else:
            print(f"[INFO] Конфиг '{cfg_path}' не найден, используются значения по умолчанию/CLI")

    # Приоритет аргументов командной строки над конфигом
    cli_overrides = ["input_dir", "output", "provider", "model", "api_base", "api_key",
                     "delay", "request_timeout", "retries", "retry_delay",
                     "cache_file", "prompt", "thinking",
                     "city_aggregation_list"]
    for key in cli_overrides:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    if args.no_cache_write:
        cfg["no_cache_write"] = True
    # Флаги агрегации по городам переопределяют конфиг
    if getattr(args, "city_aggregation", None):
        cfg["city_aggregation_enabled"] = True
    elif getattr(args, "no_city_aggregation", None):
        cfg["city_aggregation_enabled"] = False

    if cfg["prompt"] is None or str(cfg["prompt"]).strip() == "":
        cfg["prompt"] = DEFAULT_PROMPT_TEMPLATE

    if not isinstance(cfg.get("city_aggregation_list"), list):
        print("[ERROR] city_aggregation_list в конфиге должен быть списком строк")
        sys.exit(1)

    return cfg


def main():
    parser = argparse.ArgumentParser(
        description="Получение дорог РЖД относительно адресов из JSON через LLM (Ollama / Cloud.ru). "
                    "Параметры читаются из конфигурационного файла (config.json), "
                    "аргументы командной строки переопределяют конфиг.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="config.json",
                        help="Путь к конфигурационному JSON файлу")
    parser.add_argument("--no-config", action="store_true",
                        help="Не использовать конфигурационный файл (только CLI/значения по умолчанию)")
    parser.add_argument("--input-dir", default=None,
                        help="Директория с входными JSON файлами (переопределяет конфиг)")
    parser.add_argument("--output", default=None,
                        help="Выходной JSON файл")
    parser.add_argument("--provider", choices=["ollama", "cloudru"], default=None,
                        help="Провайдер LLM: ollama или cloudru (Cloud.ru)")
    parser.add_argument("--model", default=None,
                        help="Модель LLM (для ollama, напр. llama3; для cloudru, напр. GigaChat-Max)")
    parser.add_argument("--api-base", default=None,
                        help="Базовый URL API. По умолчанию: ollama=http://localhost:11434, "
                             "cloudru=https://ai.cloud.ru/api/llm/v1")
    parser.add_argument("--api-key", default=None,
                        help="API-ключ для Cloud.ru (или переменная окружения CLOUD_RU_API_KEY)")
    parser.add_argument("--delay", type=float, default=None,
                        help="Таймаут (пауза) в секундах между запросами к LLM")
    parser.add_argument("--request-timeout", type=int, default=None,
                        help="Таймаут одного HTTP-запроса к LLM, секунд")
    parser.add_argument("--retries", type=int, default=None,
                        help="Количество попыток при ошибке запроса")
    parser.add_argument("--retry-delay", type=float, default=None,
                        help="Пауза между повторными попытками, секунд")
    parser.add_argument("--cache-file", default=None,
                        help="Файл кеша ответов LLM")
    parser.add_argument("--no-cache-write", action="store_true",
                        help="Не сохранять новые ответы в кеш")
    parser.add_argument("--prompt", default=None,
                        help="Шаблон промпта, плейсхолдер {address}")
    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument("--thinking", action="store_true", default=None,
                                help="Ollama: включить рассуждения (think=true)")
    thinking_group.add_argument("--no-thinking", action="store_true", default=None,
                                help="Ollama: отключить рассуждения (think=false)")
    city_group = parser.add_mutually_exclusive_group()
    city_group.add_argument("--city-aggregation", action="store_true", default=None,
                            help="Включить сокращение адресов до 'г.<Город>' по списку городов из конфига")
    city_group.add_argument("--no-city-aggregation", action="store_true", default=None,
                            help="Выключить сокращение адресов по городам (переопределяет конфиг)")
    parser.add_argument("--city-aggregation-list", nargs="+", default=None,
                        help="Список городов для сокращения (переопределяет конфиг)")

    args = parser.parse_args()

    cfg = load_config(args)

    # Флаги --thinking/--no-thinking переопределяют конфиг
    if args.no_thinking:
        cfg["thinking"] = False
    elif args.thinking:
        cfg["thinking"] = True

    if not cfg["input_dir"]:
        print("[ERROR] Не задан input_dir: укажите его в конфиге или через --input-dir")
        sys.exit(1)

    # Значения по умолчанию для провайдера
    if cfg["api_base"] is None:
        cfg["api_base"] = ("http://localhost:11434" if cfg["provider"] == "ollama"
                           else "https://ai.cloud.ru/api/llm/v1")
    if cfg["model"] is None:
        cfg["model"] = "llama3" if cfg["provider"] == "ollama" else "GigaChat-Max"

    input_dir = Path(cfg["input_dir"])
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

    cache_path = Path(cfg["cache_file"])
    cache = load_cache(cache_path)
    print(f"[INFO] Записей в кеше: {len(cache)}")

    # Агрегация адресов по городам (сокращение до "г.<Город>")
    city_pattern = None
    if cfg.get("city_aggregation_enabled"):
        city_pattern = build_city_matcher(cfg.get("city_aggregation_list") or [])
        if city_pattern is None:
            print("[WARN] city_aggregation_enabled=true, но список городов пуст — агрегация выключена")
        else:
            print(f"[INFO] Агрегация по городам включена: {cfg['city_aggregation_list']}")

    client = build_client(cfg)
    thinking_desc = {None: "не управляем", True: "включены", False: "отключены"}\
        .get(cfg.get("thinking"), str(cfg.get("thinking")))
    print(f"[INFO] Провайдер: {cfg['provider']}, модель: {cfg['model']}, "
          f"endpoint: {cfg['api_base']}, пауза между запросами: {cfg['delay']} c, "
          f"таймаут запроса: {cfg['request_timeout']} c, рассуждения (ollama): {thinking_desc}")

    results, stats = process(
        objects=objects,
        client=client,
        cache=cache,
        cache_path=cache_path,
        prompt_template=cfg["prompt"],
        delay=float(cfg["delay"]),
        retries=int(cfg["retries"]),
        retry_delay=float(cfg["retry_delay"]),
        no_cache_write=bool(cfg["no_cache_write"]),
        city_pattern=city_pattern,
    )

    output_path = Path(cfg["output"])
    output_path.parent.mkdir(parents=True, exist_ok=True) if output_path.parent != Path("") else None
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n[SUMMARY]")
    print(f"  Объектов обработано : {len(results)}")
    print(f"  Агрегировано городов: {stats['aggregated']}")
    print(f"  Попаданий в кеш     : {stats['cache_hits']}")
    print(f"  Запросов к LLM      : {stats['llm_queries']}")
    print(f"  Ошибок              : {stats['errors']}")
    print(f"  Результат сохранен  : {output_path.resolve()}")


if __name__ == "__main__":
    main()
