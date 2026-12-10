#!/usr/bin/env python3
"""
Automated Bot Tester for poemai Chatbots
Extracts the testing functionality from deploy_case_manager_and_auto_test.py
"""

import argparse
import json
import logging
import os
import time
import uuid
import zoneinfo
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional

import boto3
import requests
import yaml
from jinja2 import Template
from poemai_utils.enum_utils import add_enum_attrs
from poemai_utils.openai.ask_lean import AskLean
from poemai_utils.time_utils import current_time_iso
from pydantic import BaseModel

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
_logger = logging.getLogger(__name__)


class LanaguageCode(str, Enum):
    de = "de"  # German
    tr = "tr"  # Turkish
    uk = "uk"  # Ukrainian
    ar = "ar"  # Arabic
    prs = "prs"  # Dari
    ti = "ti"  # Tigrinya
    fa = "fa"  # Persian (Farsi)
    ru = "ru"  # Russian
    ta = "ta"  # Tamil
    pt = "pt"  # Portuguese
    sq = "sq"  # Albanian
    ps = "ps"  # Pashto
    fr = "fr"  # French
    it = "it"  # Italian
    ku = "ku"  # Kurdish Kurmanji
    es = "es"  # Spanish
    so = "so"  # Somali
    en = "en"  # English
    sr = "sr"  # Serbian
    hu = "hu"  # Hungarian
    ckb = "ckb"  # Kurdish Sorani
    bs = "bs"  # Bosnian
    kmr = "kmr"  # Kurdish Badini
    am = "am"  # Amharic
    hr = "hr"  # Croatian
    th = "th"  # Thai
    bo = "bo"  # Tibetan
    pl = "pl"  # Polish
    zh = "zh"  # Chinese Mandarin
    ln = "ln"  # Lingala
    mk = "mk"  # Macedonian
    arq = "arq"  # Maghrebi Arabic
    uz = "uz"  # Uzbek
    ro = "ro"  # Romanian
    sl = "sl"  # Slovenian
    sw = "sw"  # Swahili
    ur = "ur"  # Urdu
    si = "si"  # Sinhala
    byn = "byn"  # Bilen
    vi = "vi"  # Vietnamese
    tl = "tl"  # Tagalog (Filipino)
    tig = "tig"  # Tigre
    zza = "zza"  # Kurdish Zazaki


add_enum_attrs(
    {
        LanaguageCode.de: {
            "language_name": "German",
            "iso639_1": "de",
            "language_name_de": "Deutsch",
        },
        LanaguageCode.tr: {
            "language_name": "Turkish",
            "iso639_1": "tr",
            "language_name_de": "Türkisch",
        },
        LanaguageCode.uk: {
            "language_name": "Ukrainian",
            "iso639_1": "uk",
            "language_name_de": "Ukrainisch",
        },
        LanaguageCode.ar: {
            "language_name": "Arabic",
            "iso639_1": "ar",
            "language_name_de": "Arabisch",
        },
        LanaguageCode.prs: {
            "language_name": "Dari",
            "iso639_1": "prs",
            "language_name_de": "Dari",
        },
        LanaguageCode.ti: {
            "language_name": "Tigrinya",
            "iso639_1": "ti",
            "language_name_de": "Tigrinya",
        },
        LanaguageCode.fa: {
            "language_name": "Persian (Farsi)",
            "iso639_1": "fa",
            "language_name_de": "Persisch (Farsi)",
        },
        LanaguageCode.ru: {
            "language_name": "Russian",
            "iso639_1": "ru",
            "language_name_de": "Russisch",
        },
        LanaguageCode.ta: {
            "language_name": "Tamil",
            "iso639_1": "ta",
            "language_name_de": "Tamil",
        },
        LanaguageCode.pt: {
            "language_name": "Portuguese",
            "iso639_1": "pt",
            "language_name_de": "Portugiesisch",
        },
        LanaguageCode.sq: {
            "language_name": "Albanian",
            "iso639_1": "sq",
            "language_name_de": "Albanisch",
        },
        LanaguageCode.ps: {
            "language_name": "Pashto",
            "iso639_1": "ps",
            "language_name_de": "Paschtu",
        },
        LanaguageCode.fr: {
            "language_name": "French",
            "iso639_1": "fr",
            "language_name_de": "Französisch",
        },
        LanaguageCode.it: {
            "language_name": "Italian",
            "iso639_1": "it",
            "language_name_de": "Italienisch",
        },
        LanaguageCode.ku: {
            "language_name": "Kurdish Kurmanji",
            "iso639_1": "ku",
            "language_name_de": "Kurdisch (Kurmandschi)",
        },
        LanaguageCode.es: {
            "language_name": "Spanish",
            "iso639_1": "es",
            "language_name_de": "Spanisch",
        },
        LanaguageCode.so: {
            "language_name": "Somali",
            "iso639_1": "so",
            "language_name_de": "Somali",
        },
        LanaguageCode.en: {
            "language_name": "English",
            "iso639_1": "en",
            "language_name_de": "Englisch",
        },
        LanaguageCode.sr: {
            "language_name": "Serbian",
            "iso639_1": "sr",
            "language_name_de": "Serbisch",
        },
        LanaguageCode.hu: {
            "language_name": "Hungarian",
            "iso639_1": "hu",
            "language_name_de": "Ungarisch",
        },
        LanaguageCode.ckb: {
            "language_name": "Kurdish Sorani",
            "iso639_1": "ckb",
            "language_name_de": "Kurdisch (Sorani)",
        },
        LanaguageCode.bs: {
            "language_name": "Bosnian",
            "iso639_1": "bs",
            "language_name_de": "Bosnisch",
        },
        LanaguageCode.kmr: {
            "language_name": "Kurdish Badini",
            "iso639_1": "kmr",
            "language_name_de": "Kurdisch (Badini)",
        },
        LanaguageCode.am: {
            "language_name": "Amharic",
            "iso639_1": "am",
            "language_name_de": "Amharisch",
        },
        LanaguageCode.hr: {
            "language_name": "Croatian",
            "iso639_1": "hr",
            "language_name_de": "Kroatisch",
        },
        LanaguageCode.th: {
            "language_name": "Thai",
            "iso639_1": "th",
            "language_name_de": "Thailändisch",
        },
        LanaguageCode.bo: {
            "language_name": "Tibetan",
            "iso639_1": "bo",
            "language_name_de": "Tibetisch",
        },
        LanaguageCode.pl: {
            "language_name": "Polish",
            "iso639_1": "pl",
            "language_name_de": "Polnisch",
        },
        LanaguageCode.zh: {
            "language_name": "Chinese Mandarin",
            "iso639_1": "zh",
            "language_name_de": "Chinesisch (Mandarin)",
        },
        LanaguageCode.ln: {
            "language_name": "Lingala",
            "iso639_1": "ln",
            "language_name_de": "Lingala",
        },
        LanaguageCode.mk: {
            "language_name": "Macedonian",
            "iso639_1": "mk",
            "language_name_de": "Mazedonisch",
        },
        LanaguageCode.arq: {
            "language_name": "Maghrebi Arabic",
            "iso639_1": "arq",
            "language_name_de": "Arabisch (Maghrebi)",
        },
        LanaguageCode.uz: {
            "language_name": "Uzbek",
            "iso639_1": "uz",
            "language_name_de": "Usbekisch",
        },
        LanaguageCode.ro: {
            "language_name": "Romanian",
            "iso639_1": "ro",
            "language_name_de": "Rumänisch",
        },
        LanaguageCode.sl: {
            "language_name": "Slovenian",
            "iso639_1": "sl",
            "language_name_de": "Slowenisch",
        },
        LanaguageCode.sw: {
            "language_name": "Swahili",
            "iso639_1": "sw",
            "language_name_de": "Suaheli",
        },
        LanaguageCode.ur: {
            "language_name": "Urdu",
            "iso639_1": "ur",
            "language_name_de": "Urdu",
        },
        LanaguageCode.si: {
            "language_name": "Sinhala",
            "iso639_1": "si",
            "language_name_de": "Singhalesisch",
        },
        LanaguageCode.byn: {
            "language_name": "Bilen",
            "iso639_1": "byn",
            "language_name_de": "Bilen",
        },
        LanaguageCode.vi: {
            "language_name": "Vietnamese",
            "iso639_1": "vi",
            "language_name_de": "Vietnamesisch",
        },
        LanaguageCode.tl: {
            "language_name": "Tagalog (Filipino)",
            "iso639_1": "tl",
            "language_name_de": "Tagalog (Filipino)",
        },
        LanaguageCode.tig: {
            "language_name": "Tigre",
            "iso639_1": "tig",
            "language_name_de": "Tigre",
        },
        LanaguageCode.zza: {
            "language_name": "Kurdish Zazaki",
            "iso639_1": "zza",
            "language_name_de": "Kurdisch (Zazaki)",
        },
    }
)


class ApiConfig(BaseModel):
    base_url: str


class Scenario(BaseModel):
    name: str
    situation: str
    check_template: str = None
    max_turns: Optional[int] = None
    check_instructions: str = None
    scenario_languages: list[LanaguageCode] = [LanaguageCode.de]
    skip: Optional[bool] = False
    accept_incomplete_case: Optional[bool] = False


class Config(BaseModel):
    api: ApiConfig
    corpus_key: str
    model: str = "GPT_4_1"
    judge_model: Optional[str] = None
    judge_reasoning_effort: Optional[str] = None
    prompt_template: str
    check_template: str = None
    max_turns: int = 20
    scenarios: list[Scenario] = []
    test_set_title: Optional[str] = None
    debug_url_template: Optional[str] = None
    conversation_url_template: Optional[str] = None
    run_check_with_json_mode: bool = False


class BotTestResultStatus(str, Enum):
    OK = "OK"
    NOK = "NOK"
    SKIPPED = "SKIPPED"


class BotTestResult(BaseModel):
    test_passed: BotTestResultStatus
    description: str


class ActionDurationMeasurement(BaseModel):
    action_name: str
    action_duration: float


class BotTestResultRecord(BaseModel):
    test_name: str
    test_result: BotTestResult
    test_time: str
    test_case_id: str
    test_case_description: str
    test_check_instructions: Optional[str] = None
    case_manager_id: str
    managed_case_id: str
    corpus_key: str
    test_case_language: LanaguageCode
    action_durations: list[ActionDurationMeasurement] = []
    debug_view_url: Optional[str] = None
    conversation_view_url: Optional[str] = None


class BotTestResultsReport(BaseModel):
    test_results: list[BotTestResultRecord] = []
    test_set_title: str = ""
    test_run_start_time: str
    report_url: Optional[str] = None


def load_config(path):
    """Load test configuration from YAML file"""
    with open(path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)
        try:
            return Config(**config_data)
        except Exception as e:
            _logger.error(f"Error validating config: {e}")
            raise


def make_url_base(api_cfg, corpus_key):
    """Create base URL for API calls"""
    return f"{api_cfg.base_url.rstrip('/')}/{corpus_key}"


def create_new_case(url_base, headers, test_name):
    """Create a new case for testing"""
    _logger.info(
        f"{test_name:<30}: Creating new case; Getting corpus metadata from {url_base}"
    )
    r = requests.get(url_base)
    r.raise_for_status()
    data = r.json()
    cm_id = data["ui_settings"]["case_manager"]["case_manager_default_case_manager_id"]
    url = f"{url_base}/case_managers/{cm_id}/managed_cases"
    r2 = requests.post(url, headers=headers, json={})
    r2.raise_for_status()
    case = r2.json()
    _logger.info(f"New case: {case['managed_case_id']}")
    return case


def get_case_conversation(url_base, case):
    """Get conversation for a case"""
    cm = case["case_manager_id"]
    mc = case["managed_case_id"]
    url = f"{url_base}/case_managers/{cm}/managed_cases/{mc}/conversation"
    r = requests.get(url)
    r.raise_for_status()

    retval = r.json()

    _logger.info(
        f"Case state: {retval.get('case_state', 'UNKNOWN')}, "
        f"Current conversation ID: {retval.get('current_conversation_id', 'N/A')}"
    )

    return retval


def is_completed(conv):
    """Check if conversation is completed"""
    return conv.get("case_state") == "CASE_COMPLETED"


def poll_until_user_turn(
    url_base, case, headers, interval=0.5, max_retries=60, test_name=""
):
    """Poll until it's the user's turn or case is completed"""
    for _ in range(max_retries):
        conv = get_case_conversation(url_base, case)
        if conv["case_state"] == "WAITING_FOR_USER_INPUT" or is_completed(conv):
            return conv
        _logger.info(f"{test_name:<30}: Waiting for bot response...")
        time.sleep(interval)
    raise RuntimeError("Timeout waiting for bot response")


def format_conversation(conv):
    out = []
    for disp in conv["conversations_list"]:
        for item in disp["conversation_items"]:
            try:
                if (
                    not item["is_user_visible"]
                    or item["display_role"] == "BOT_PROGRESS"
                ):
                    continue
                role = "User" if item["display_role"] == "USER" else "Assistant"
                out.append(f"----------\n{role}:\n{item['content']}\n")
            except KeyError:
                # Skip items with missing required fields
                continue
    return "\n".join(out)


def last_assistant_message(conv):
    """Get the last assistant message from conversation"""
    assistant_messages = []
    for disp in conv["conversations_list"]:
        for item in disp["conversation_items"]:
            if item["display_role"] == "ASSISTANT":
                assistant_messages.append(item["content"])
    if assistant_messages:
        return assistant_messages[-1]
    return None


def _should_retry_user_message(response):
    if response.status_code != 503:
        return response.status_code in (429, 504)

    try:
        body = response.json()
    except ValueError:
        return False
    if not isinstance(body, dict):
        return False
    if "retryable" in body:
        return body["retryable"] is True
    # The assistant API currently forwards only the case worker's error text.
    return body.get("detail") == "Case processing is temporarily unavailable."


def send_user_message(url_base, case, headers, corpus_key, message):
    """Send a user message to the bot"""
    conv = get_case_conversation(url_base, case)
    if conv["case_state"] != "WAITING_FOR_USER_INPUT":
        raise RuntimeError("Not user's turn")
    cid = conv["current_conversation_id"]
    cm = case["case_manager_id"]
    mc = case["managed_case_id"]
    url = f"{url_base}/case_managers/{cm}/managed_cases/{mc}/user_messages"
    payload = {
        "corpus_key": corpus_key,
        "conversation_id": cid,
        "content": message,
        "display_role": "USER",
        "transaction_id": uuid.uuid4().hex[:8],
        "case_manager_id": cm,
        "managed_case_id": mc,
    }

    for retries_left in range(5, -1, -1):
        r = requests.post(url, headers=headers, json=payload)
        if retries_left == 0 or not _should_retry_user_message(r):
            break
        _logger.warning(
            "User message POST returned HTTP %s, retrying in 2 seconds (%s retries left)",
            r.status_code,
            retries_left,
        )
        time.sleep(2)
    r.raise_for_status()
    return r.json()


def ask_with_string_prompt(ask_instance, prompt, **kwargs):
    """Helper function to convert string prompt to messages format for AskLean"""
    messages = [{"role": "user", "content": prompt}]
    return ask_instance.ask(messages, **kwargs)


def run_scenario(scn, cfg, ask):
    # Check if scenario should be skipped
    if scn.skip:
        test_result = BotTestResult(
            test_passed=BotTestResultStatus.SKIPPED,
            description="Test skipped as configured",
        )
        languages = (
            scn.scenario_languages if scn.scenario_languages else [LanaguageCode.de]
        )
        return [
            BotTestResultRecord(
                test_name=scn.name,
                test_result=test_result,
                test_time=current_time_iso(),
                test_case_id="",
                test_case_description=scn.situation,
                test_check_instructions=scn.check_instructions,
                case_manager_id="",
                managed_case_id="",
                corpus_key=cfg.corpus_key,
                test_case_language=lang,
                action_durations=[],
            )
            for lang in languages
        ]

    url_base = make_url_base(cfg.api, cfg.corpus_key)
    test_results = []
    languages = scn.scenario_languages if scn.scenario_languages else ["de"]
    for language in map(LanaguageCode, languages):
        case_object = None

        try:
            action_durations = []
            headers = {"Accept-Language": f"{language.value};q=0.9"}
            start_time = time.time()
            case_object = create_new_case(url_base, headers, scn.name)
            end_time = time.time()
            action_durations.append(
                ActionDurationMeasurement(
                    action_name="create_new_case",
                    action_duration=end_time - start_time,
                )
            )

            prompt_tmpl = (
                Template(cfg.prompt_template)
                if cfg.prompt_template is not None
                else None
            )
            check_template = (
                Template(cfg.check_template) if cfg.check_template is not None else None
            )
            max_turns = (
                scn.max_turns
                if scn.max_turns is not None
                else (cfg.max_turns if cfg.max_turns is not None else 20)
            )

            for turn in range(max_turns):
                _logger.info(f"Warte auf Bot-Antwort (Zug {turn + 1}/{max_turns})")
                start_time = time.time()
                conv = poll_until_user_turn(url_base, case_object, headers)
                end_time = time.time()
                action_durations.append(
                    ActionDurationMeasurement(
                        action_name="wait_for_bot_response",
                        action_duration=end_time - start_time,
                    )
                )
                _logger.info("Antwort erhalten")

                last_assistant_msg = last_assistant_message(conv)
                if last_assistant_msg:
                    _logger.info(f"Letzte Bot-Antwort: {last_assistant_msg}")
                if is_completed(conv):
                    _logger.info("Conversation abgeschlossen nach %d Turns", turn)
                    break

                conv_text = format_conversation(conv)
                prompt = prompt_tmpl.render(
                    situation=scn.situation,
                    conversation_text=conv_text,
                    language=language.language_name,
                )
                _logger.info("Prompt an LLM:\n%s", prompt)
                response = ask_with_string_prompt(ask, prompt)
                reply = (
                    response.choices[0].message.content
                    if hasattr(response, "choices")
                    else str(response)
                )
                _logger.info("Tester antwortet: %s", reply.strip())

                send_user_message(url_base, case_object, headers, cfg.corpus_key, reply)

            # Check if case completed
            case_completed = is_completed(conv)

            if not case_completed and not scn.accept_incomplete_case:
                # Case not completed and we don't accept incomplete cases
                test_result = BotTestResult(
                    test_passed=BotTestResultStatus.NOK,
                    description="Konversation nicht abgeschlossen.",
                )
                test_result_record = BotTestResultRecord(
                    test_name=scn.name,
                    test_result=test_result,
                    test_time=current_time_iso(),
                    test_case_id=case_object["managed_case_id"],
                    test_case_description=scn.situation,
                    test_case_language=language,
                    case_manager_id=case_object["case_manager_id"],
                    managed_case_id=case_object["managed_case_id"],
                    action_durations=action_durations,
                    corpus_key=cfg.corpus_key,
                )
                test_results.append(test_result_record)
                _logger.info("Konversation nicht abgeschlossen.")
                continue

            # Optional: Check-Prompt ausführen
            if scn.check_instructions:
                _logger.info("Check-Prompt ausführen")

                conv = get_case_conversation(url_base, case_object)
                conv_text = format_conversation(conv)

                test_result_schema = json.dumps(BotTestResult.model_json_schema())

                # Determine case completion status for check prompt
                case_completion_status = (
                    "completed"
                    if case_completed
                    else "not completed (max turns reached)"
                )

                # Use the proper check template from config, not just the instructions
                if check_template is not None:
                    check_prompt = check_template.render(
                        conversation_text=conv_text,
                        situation=scn.situation,
                        check_instructions=scn.check_instructions,
                        test_result_schema=test_result_schema,
                        language=language.language_name,
                        case_completion_status=case_completion_status,
                    )
                else:
                    # Fallback to just using check_instructions as a simple template
                    check_instructions_template = Template(scn.check_instructions)
                    check_prompt = check_instructions_template.render(
                        conversation_text=conv_text,
                        situation=scn.situation,
                        check_instructions=scn.check_instructions,
                        test_result_schema=test_result_schema,
                        language=language.language_name,
                        case_completion_status=case_completion_status,
                    )

                _logger.info("Check-Prompt an LLM:\n%s", check_prompt)

                judge_options = {}
                if cfg.judge_model:
                    judge_options["model"] = AskLean.OPENAI_MODEL[cfg.judge_model]
                if cfg.judge_reasoning_effort is not None:
                    judge_options["reasoning_effort"] = cfg.judge_reasoning_effort
                    # Reasoning and the JSON verdict share the completion budget.
                    judge_options["max_tokens"] = 8192

                # Use JSON mode if configured to ensure reliable parsing
                if cfg.run_check_with_json_mode:
                    try:
                        response = ask_with_string_prompt(
                            ask,
                            check_prompt,
                            response_format={"type": "json_object"},
                            **judge_options,
                        )
                        # Extract content from AskLean response
                        result = response.choices[0].message.content
                    except (TypeError, AttributeError) as e:
                        # Fall back when JSON mode or the response format is unsupported.
                        _logger.warning(
                            f"Ask class doesn't support JSON mode or response format differs: "
                            f"{e}, falling back to regular mode"
                        )
                        response = ask_with_string_prompt(
                            ask, check_prompt, **judge_options
                        )
                        result = (
                            response.choices[0].message.content
                            if hasattr(response, "choices")
                            else str(response)
                        )
                else:
                    response = ask_with_string_prompt(
                        ask, check_prompt, **judge_options
                    )
                    result = (
                        response.choices[0].message.content
                        if hasattr(response, "choices")
                        else str(response)
                    )

                try:

                    test_result = BotTestResult(**json.loads(result))
                except Exception as e:
                    _logger.error(f"Error parsing test result: {e}")
                    test_result = BotTestResult(
                        test_passed=BotTestResultStatus.NOK,
                        description=f"Fehler beim Parsen des Testresultats: {e}",
                    )

                test_result_record = BotTestResultRecord(
                    test_name=scn.name,
                    test_result=test_result,
                    test_time=current_time_iso(),
                    test_case_id=case_object["managed_case_id"],
                    test_case_description=scn.situation,
                    test_case_language=language,
                    case_manager_id=case_object["case_manager_id"],
                    managed_case_id=case_object["managed_case_id"],
                    action_durations=action_durations,
                    corpus_key=cfg.corpus_key,
                )
                test_results.append(test_result_record)

            else:
                # No check instructions provided
                if case_completed:
                    test_result = BotTestResult(
                        test_passed=BotTestResultStatus.OK,
                        description="Case completed successfully - no check instructions provided.",
                    )
                else:
                    # Case not completed but accept_incomplete_case is True
                    test_result = BotTestResult(
                        test_passed=BotTestResultStatus.OK,
                        description=(
                            "Case not completed but accepted as incomplete - "
                            "no check instructions provided."
                        ),
                    )

                test_result_record = BotTestResultRecord(
                    test_name=scn.name,
                    test_result=test_result,
                    test_time=current_time_iso(),
                    test_case_id=case_object["managed_case_id"],
                    test_case_description=scn.situation,
                    test_case_language=language,
                    case_manager_id=case_object["case_manager_id"],
                    managed_case_id=case_object["managed_case_id"],
                    action_durations=action_durations,
                    corpus_key=cfg.corpus_key,
                )
                test_results.append(test_result_record)

                print(f"[{scn.name}] Scenario done.")
        except Exception as e:
            _logger.error(
                f"Error occurred while processing scenario {scn.name} for language "
                f"{language.language_name}: {e}"
            )
            test_result = BotTestResult(
                test_passed=BotTestResultStatus.NOK,
                description=f"Fehler beim Verarbeiten des Szenarios: {e}",
            )
            test_result_record = BotTestResultRecord(
                test_name=scn.name,
                test_result=test_result,
                test_time=current_time_iso(),
                test_case_id=(
                    case_object.get("managed_case_id", "") if case_object else ""
                ),
                test_case_description=scn.situation,
                test_case_language=language,
                case_manager_id=(
                    case_object.get("case_manager_id", "") if case_object else ""
                ),
                managed_case_id=(
                    case_object.get("managed_case_id", "") if case_object else ""
                ),
                action_durations=(
                    action_durations if "action_durations" in locals() else []
                ),
                corpus_key=cfg.corpus_key,
            )
            test_results.append(test_result_record)

    for tr in test_results:
        _logger.info(
            f"Test {tr.test_name} - Ergebnis: {tr.test_result.test_passed.value} - "
            f"Beschreibung: {tr.test_result.description}"
        )
    return test_results


def calc_report_html(test_results_report):
    """Generate HTML report from test results"""
    test_results = test_results_report.test_results
    test_set_title = test_results_report.test_set_title
    test_run_start_time_utc_iso = test_results_report.test_run_start_time
    swiss_tz = zoneinfo.ZoneInfo("Europe/Zurich")
    dt_utc = datetime.fromisoformat(test_run_start_time_utc_iso)
    dt_swiss = dt_utc.astimezone(swiss_tz)
    test_run_start_time_local_time_swiss_format = dt_swiss.strftime("%d.%m.%Y %H:%M:%S")

    HTML_TEMPLATE = """<!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Chatbot Test Report</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css"
              rel="stylesheet">
        <style>
            .table td, .table th { vertical-align: middle; }
            pre { white-space: pre-wrap; word-break: break-word; }
        </style>
    </head>
    <body>
        <div class="container mt-5">
            <h1 class="mb-4">Chatbot Test Report ({{ test_set_title }})</h1>
            <p><strong>Test Run Start Time:</strong>
                {{ test_run_start_time_local_time_swiss_format }}</p>
            <table class="table table-bordered table-striped">
                <thead class="table-light">
                    <tr>
                        <th>Name</th>
                        <th>Result</th>
                        <th>Language</th>
                        <th>Description</th>
                        <th>Debug Link</th>
                        <th>Conversation Link</th>
                    </tr>
                </thead>
                <tbody>
                    {% for row in test_results %}
                    <tr>
                        <td>{{ row.test_name }}</td>
                        <td>
                            {% if row.test_result.test_passed == "OK" %}
                                <span class="text-success fw-bold">OK</span>
                            {% elif row.test_result.test_passed == "SKIPPED" %}
                                <span class="text-secondary fw-bold">SKIPPED</span>
                            {% else %}
                                <span class="text-danger fw-bold">NOK</span>
                            {% endif %}
                        </td>
                        <td>{{ row.test_case_language }}</td>
                        <td><pre>{{ row.test_result.description }}</pre></td>
                        <td>
                            {% if row.debug_view_url %}
                                <a href="{{ row.debug_view_url }}" target="_blank">Debug</a>
                            {% endif %}
                        </td>
                         <td>
                            {% if row.conversation_view_url %}
                                <a href="{{ row.conversation_view_url }}"
                                   target="_blank">Conversation</a>
                            {% endif %}
                        </td>
                    </tr>
                    {% endfor %}
                </tbody>
            </table>
        </div>

        <script
            src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js"></script>
    </body>
    </html>"""
    tmpl = Template(HTML_TEMPLATE)
    return tmpl.render(
        test_results=test_results,
        test_set_title=test_set_title,
        test_run_start_time_local_time_swiss_format=test_run_start_time_local_time_swiss_format,
    )


def publish_report_to_s3(s3_url, test_results_report):
    """Publish HTML report to S3"""
    if not s3_url.startswith("s3://"):
        raise ValueError(f"Invalid S3 URL: {s3_url}")

    s3_url = s3_url[5:]  # Remove "s3://" prefix
    bucket_name = s3_url.split("/")[0]
    object_key = "/".join(s3_url.split("/")[1:])

    _logger.info(
        f"Publishing test results to S3 bucket {bucket_name} with key {object_key}"
    )

    report_html = calc_report_html(test_results_report)

    # Upload to S3
    s3_client = boto3.client("s3")
    s3_client.put_object(
        Bucket=bucket_name,
        Key=object_key,
        Body=report_html,
        ContentType="text/html",
    )

    _logger.info(f"Test results published to {s3_url}")

    region = os.environ.get("AWS_REGION", "eu-central-2")
    public_url = f"https://{bucket_name}.s3.{region}.amazonaws.com/{object_key}"
    _logger.info(f"\n{'#'*80}\nView the report at: \n{public_url}\n{'#'*80}\n")
    return public_url


def calc_view_urls(
    test_result, debug_url_template=None, conversation_url_template=None
):
    """Calculate view URLs for test results"""
    if not test_result.case_manager_id or not test_result.managed_case_id:
        return None, None

    debug_url = None
    conversation_url = None

    if debug_url_template:
        debug_url = debug_url_template.format(
            corpus_key=test_result.corpus_key,
            case_manager_id=test_result.case_manager_id,
            managed_case_id=test_result.managed_case_id,
        )

    if conversation_url_template:
        conversation_url = conversation_url_template.format(
            corpus_key=test_result.corpus_key,
            case_manager_id=test_result.case_manager_id,
            managed_case_id=test_result.managed_case_id,
        )

    return debug_url, conversation_url


def safe_run_scenario(scn, cfg, ask):
    """Run scenario with error handling"""
    try:
        return run_scenario(scn, cfg, ask)
    except Exception as e:
        _logger.exception(f"Error running scenario {scn.name}: {e}")
        return [
            BotTestResultRecord(
                test_name=scn.name,
                test_result=BotTestResult(
                    test_passed=BotTestResultStatus.NOK,
                    description=f"Scenario failed with error: {str(e)}",
                ),
                test_time=current_time_iso(),
                test_case_id="",
                test_case_description=scn.situation,
                test_check_instructions=scn.check_instructions,
                case_manager_id="",
                managed_case_id="",
                test_case_language=LanaguageCode.de,
                action_durations=[],
                corpus_key=cfg.corpus_key,
            )
        ]


def main():
    """Main function"""
    p = argparse.ArgumentParser(description="Automated Chatbot Tester")
    p.add_argument(
        "--config",
        "-c",
        required=True,
        help="Path to the test scenarios / configuration file",
    )
    p.add_argument(
        "--results-dir",
        "-r",
        required=False,
        help="Directory to save test results",
    )
    p.add_argument(
        "--publish-s3-url",
        "-p",
        required=False,
        help="S3 URL to publish the test results",
    )
    args = p.parse_args()

    results_dir = Path(args.results_dir) if args.results_dir else Path(".")

    cfg = load_config(args.config)
    ask = AskLean(
        model=getattr(AskLean.OPENAI_MODEL, cfg.model),
        openai_api_key=os.environ.get("OPENAI_API_KEY"),
    )

    test_results_report = BotTestResultsReport(
        test_set_title=cfg.test_set_title or "",
        test_run_start_time=current_time_iso(),
    )

    test_results = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        future_to_scenario = {
            executor.submit(safe_run_scenario, scn, cfg, ask): scn
            for scn in cfg.scenarios
        }
        for future in as_completed(future_to_scenario):
            scenario_results = future.result()
            test_results.extend(scenario_results)

    test_results_report.test_results = test_results

    # Add view URLs if templates provided in config
    for tr in test_results:
        debug_url, conversation_url = calc_view_urls(
            tr, cfg.debug_url_template, cfg.conversation_url_template
        )
        tr.debug_view_url = debug_url
        tr.conversation_view_url = conversation_url

    # Publish to S3 if requested
    if args.publish_s3_url:
        public_url = publish_report_to_s3(args.publish_s3_url, test_results_report)
        test_results_report.report_url = public_url

    # Save results to JSON file
    test_results_filename = "test_results.json"
    with open(results_dir / test_results_filename, "w") as f:
        f.write(
            json.dumps(
                test_results_report.model_dump(),
                default=str,
                ensure_ascii=False,
                indent=4,
            )
        )

    # Print summary
    failed_tests = 0
    total_tests = 0
    for tr in test_results:
        total_tests += 1
        status = (
            "✅"
            if tr.test_result.test_passed == BotTestResultStatus.OK
            else "❌" if tr.test_result.test_passed == BotTestResultStatus.NOK else "⏭️"
        )
        if tr.test_result.test_passed == BotTestResultStatus.NOK:
            failed_tests += 1
        _logger.info(
            f"{status} {tr.test_name} ({tr.test_case_language}): {tr.test_result.description}"
        )

    _logger.info(
        "All scenarios completed. Results saved to %s",
        test_results_filename,
    )

    # Print final summary
    passed_tests = sum(
        1 for tr in test_results if tr.test_result.test_passed == BotTestResultStatus.OK
    )
    skipped_tests = sum(
        1
        for tr in test_results
        if tr.test_result.test_passed == BotTestResultStatus.SKIPPED
    )

    _logger.info(
        f"Test Summary: {passed_tests} passed, {failed_tests} failed, "
        f"{skipped_tests} skipped, {total_tests} total"
    )

    # Exit with non-zero code if any tests failed (for GitHub Actions)
    if failed_tests > 0:
        _logger.error(f"❌ {failed_tests} test(s) failed. Exiting with error code 1.")
        exit(1)
    else:
        _logger.info("✅ All tests passed!")
        exit(0)


if __name__ == "__main__":
    main()
