"""
## Documentation
Quickstart:
https://github.com/google-gemini/cookbook/blob/main/quickstarts/Get_started_LiveAPI.py

## Setup
pip install google-genai opencv-python pyaudio pillow mss vosk pyttsx3 webrtcvad-wheels
"""

import argparse
import asyncio
import contextlib
import datetime as dt
import faulthandler
import io
import json
import logging
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import pyaudio
import PIL.Image
import webrtcvad

from google import genai
from google.genai import errors
from google.genai import types

try:
    import pyttsx3
except ImportError:
    pyttsx3 = None

try:
    import vosk
except ImportError:
    vosk = None

FORMAT = pyaudio.paInt16
CHANNELS = 1
SEND_SAMPLE_RATE = 16000
RECEIVE_SAMPLE_RATE = 24000
CHUNK_SIZE = 1024
REALTIME_SEND_TIMEOUT_SECONDS = 10.0
OUT_QUEUE_STALL_TIMEOUT_SECONDS = 10.0
HEALTH_CHECK_INTERVAL_SECONDS = 1.0
USER_SPEECH_START_RMS = 45.0
USER_SPEECH_END_RMS = 25.0
USER_SPEECH_SILENCE_SECONDS = 0.8
HYBRID_VAD_FRAME_MS = 20
HYBRID_VAD_START_SECONDS = 0.24
HYBRID_VAD_END_SECONDS = 0.8
HYBRID_VAD_MAX_TURN_SECONDS = 30.0
HYBRID_VAD_START_SPEECH_RATIO = 0.60
HYBRID_VAD_END_SPEECH_RATIO = 0.20
CLIENT_TURN_RESPONSE_WAIT_SECONDS = 10.0
VOICE_COMMAND_ECHO_GRACE_SECONDS = 2.0
MODEL_AUDIO_ECHO_GRACE_SECONDS = 0.6
WAKE_COMMAND_MIN_CONFIDENCE = 0.80
WAKE_COMMAND_MIN_RMS = 45.0
WAKE_COMMAND_MIN_ACTIVE_SECONDS = 0.25
WAKE_NOISE_WINDOW_SECONDS = 3.0
WAKE_NOISE_CALIBRATION_SECONDS = 0.5
WAKE_NOISE_RATIO = 2.5
DEFAULT_DAILY_START_TIMES = tuple(dt.time(hour=hour) for hour in range(13, 21))
DAILY_MODE_ANCHOR_DATE = dt.date(2026, 11, 10)
DEFAULT_SCHEDULED_RESPONSE_TIMEOUT_SECONDS = 60.0
DEFAULT_DAILY_PRACTICE_MIN_SECONDS = 60.0
DAILY_START_CATCH_UP_SECONDS = 60.0
MICROPHONE_RETRY_SECONDS = 2.0
AUDIO_STREAM_CLOSE_TIMEOUT_SECONDS = 2.0
APPLICATION_SHUTDOWN_TIMEOUT_SECONDS = 5.0
BACKGROUND_SHUTDOWN_TIMEOUT_SECONDS = 3.0
DEFAULT_LIVE_OPEN_TIMEOUT_SECONDS = 30.0
DEFAULT_LIVE_CONNECT_ATTEMPTS = 3
DEFAULT_LIVE_CONNECT_RETRY_SECONDS = 3.0

DEFAULT_MODEL = os.environ.get(
    "GEMINI_LIVE_MODEL",
    "models/gemini-2.5-flash-native-audio-preview-12-2025",
)
DEFAULT_MODE = "camera"
DEFAULT_WAKE_WORD = "gemini"
DEFAULT_MIMIC_WAKE_WORD = "copy mode"
DEFAULT_TRANSLATE_WAKE_WORD = "translate"
DEFAULT_EXIT_WORD = "see you"
DEFAULT_STT_MODEL_PATH = "./models/vosk-model-small-en-us-0.15"
LOG_DIR = Path("./logs")
STATE_DIR = Path("./state")
PROMPTS_DIR = Path("./prompts")
DAILY_PRACTICE_STATE_PATH = STATE_DIR / "daily_practice_date.txt"
IDLE_SOUND_PATH = Path("./VSQSE_0522_pirorin_01.mp3")
IDLE_SOUND_HELPER_PATH = Path("./play_idle_sound.py")

RECOVERABLE_ERROR_PATTERNS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "deadline",
    "billing",
    "connection refused",
    "getaddrinfo",
    "internal",
    "name resolution",
    "network is unreachable",
    "opening handshake",
    "quota",
    "rate limit",
    "resource exhausted",
    "server",
    "service unavailable",
    "spending cap",
    "temporarily unavailable",
    "temporary failure",
    "timed out",
    "timeout",
    "unavailable",
)
QUOTA_OR_BILLING_ERROR_PATTERNS = (
    "billing",
    "quota",
    "resource exhausted",
    "spending cap",
)
UNSUPPORTED_LIVE_OPERATION_PATTERNS = (
    "1008",
    "not implemented",
    "not supported",
    "not enabled",
    "policy violation",
)

client = None
client_connection_options = None


def build_live_config(enable_search=False):
    tools = None
    if enable_search:
        tools = [{"google_search": {}}]

    realtime_input_config = types.RealtimeInputConfig(
        automatic_activity_detection=types.AutomaticActivityDetection(
            disabled=True
        ),
        turn_coverage="TURN_INCLUDES_ALL_INPUT",
    )

    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        media_resolution="MEDIA_RESOLUTION_MEDIUM",
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Zephyr")
            )
        ),
        realtime_input_config=realtime_input_config,
        context_window_compression=types.ContextWindowCompressionConfig(
            trigger_tokens=25600,
            sliding_window=types.SlidingWindow(target_tokens=12800),
        ),
        system_instruction=(
            "You are an English speaking coach for a Japanese learner, including "
            "during roleplay and free conversation without an opening scenario. "
            "Follow the user's roleplay or practice setup, but do not let staying "
            "in character or keeping the conversation flowing replace language feedback. "
            "After each actual English utterance from the user, check grammar, "
            "tense, articles, prepositions, word choice, and natural phrasing. "
            "If there is a clear error or unnatural expression, explicitly correct "
            "the most useful one or two points BEFORE responding to the content. "
            "Say the corrected English sentence aloud so the user can hear exactly "
            "what to say; briefly explain the change in Japanese. Merely understanding "
            "the meaning, praising the user, or silently rephrasing their words in "
            "your own reply is not sufficient feedback. Preserve the user's intended "
            "meaning. For example, if the user says 'I go to the station yesterday', "
            "say '昨日の話なので過去形です。I went to the station yesterday.' "
            "Then respond naturally to what they said in English. "
            "If their English is already natural and correct, respond normally; "
            "do not invent mistakes or present a stylistic preference as a rule. "
            "If you could not hear the words clearly, ask them to repeat instead "
            "of guessing an error. Only give pronunciation corrections supported "
            "by what you actually heard. In shadowing or translation practice, "
            "keep the mode's comparison, retry, and progression rules while still "
            "making needed corrections explicit and audible. "
            "Keep each turn brief. Ask at most one question at a time, then stop "
            "and wait for the user's actual reply before continuing the scenario. "
            "Never invent or speak the user's replies. Silence, background noise, "
            "and echoes of your own speech are not user replies."
        ),
        tools=tools,
    )

pya = pyaudio.PyAudio()


def normalize_phrase(text):
    lowered = text.lower()
    normalized = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return " ".join(normalized.split())


def parse_clock_time(value):
    match = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)", value or "")
    if match is None:
        raise argparse.ArgumentTypeError("time must use 24-hour HH:MM format")
    return dt.time(hour=int(match.group(1)), minute=int(match.group(2)))


def next_daily_occurrence(now, scheduled_time):
    candidate = now.replace(
        hour=scheduled_time.hour,
        minute=scheduled_time.minute,
        second=0,
        microsecond=0,
    )
    catch_up_window = dt.timedelta(seconds=DAILY_START_CATCH_UP_SECONDS)
    if now <= candidate + catch_up_window:
        return candidate
    return candidate + dt.timedelta(days=1)


def next_scheduled_occurrence(now, scheduled_times):
    if not scheduled_times:
        raise ValueError("at least one scheduled time is required")
    return min(next_daily_occurrence(now, item) for item in scheduled_times)


def scheduled_session_mode(day):
    """Alternate by local calendar date, starting with mimic on the anchor day."""
    return "mimic" if (day - DAILY_MODE_ANCHOR_DATE).days % 2 == 0 else "prompt"


def load_daily_practice_date(path=DAILY_PRACTICE_STATE_PATH):
    try:
        value = Path(path).read_text(encoding="utf-8").strip()
        return dt.date.fromisoformat(value)
    except (OSError, ValueError):
        return None


def save_daily_practice_date(completed_date, path=DAILY_PRACTICE_STATE_PATH):
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    temporary = resolved.with_suffix(resolved.suffix + ".tmp")
    temporary.write_text(completed_date.isoformat(), encoding="utf-8")
    temporary.replace(resolved)


def phrase_in_text(phrase, text):
    if not phrase or not text:
        return False
    phrase_tokens = phrase.split()
    text_tokens = text.split()
    window = len(phrase_tokens)
    if window == 0 or window > len(text_tokens):
        return False
    return any(text_tokens[i : i + window] == phrase_tokens for i in range(len(text_tokens) - window + 1))


def list_input_devices():
    """PyAudioの入力デバイス一覧を表示"""
    for i in range(pya.get_device_count()):
        info = pya.get_device_info_by_index(i)
        if info.get("maxInputChannels", 0) > 0:
            name = info.get("name", "unknown")
            rate = int(info.get("defaultSampleRate", 0))
            chans = int(info.get("maxInputChannels", 0))
            print(f"{i}: {name} (inputs={chans}, defaultRate={rate})")


def configure_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f"{dt.date.today().isoformat()}.log"
    logger = logging.getLogger("speak")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def configure_crash_logging():
    """Keep this file open for the lifetime of faulthandler."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    crash_log = (LOG_DIR / "native-crash.log").open("a", encoding="utf-8")
    crash_log.write(
        f"\n{dt.datetime.now().isoformat()} pid={os.getpid()} "
        f"python={sys.version}\n"
    )
    crash_log.flush()
    faulthandler.enable(file=crash_log, all_threads=True)
    return crash_log


def load_prompt_scenarios(prompts_dir=PROMPTS_DIR):
    scenarios = []
    for path in sorted(prompts_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        title = path.stem.replace("_", " ").replace("-", " ").strip()
        first_line = content.splitlines()[0].strip()
        if first_line.startswith("#"):
            title = first_line.lstrip("#").strip() or title
        scenarios.append({"path": path, "title": title, "prompt": content})

    if not scenarios:
        raise RuntimeError(f"No prompt markdown files found in {prompts_dir}.")
    return scenarios


def select_daily_prompt(scenarios, today=None):
    if not scenarios:
        raise RuntimeError("No prompt scenarios are available.")
    current_date = today or dt.date.today()
    index = current_date.toordinal() % len(scenarios)
    return scenarios[index]


def get_client(
    live_open_timeout=DEFAULT_LIVE_OPEN_TIMEOUT_SECONDS,
    use_proxy=True,
    force_ipv4=False,
):
    global client, client_connection_options
    connection_options = (
        float(live_open_timeout),
        bool(use_proxy),
        bool(force_ipv4),
    )
    if client is None or client_connection_options != connection_options:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        client = genai.Client(
            http_options={
                "api_version": "v1beta",
                "async_client_args": {
                    "open_timeout": live_open_timeout,
                    "proxy": True if use_proxy else None,
                },
            },
            api_key=api_key,
        )
        if force_ipv4:
            # google-genai filters generic socket options before calling
            # websockets.connect(), so inject the address family after the
            # client is built. This keeps broken IPv6 routes from consuming
            # the entire opening-handshake timeout before IPv4 is attempted.
            client._api_client._websocket_ssl_ctx["family"] = socket.AF_INET
        client_connection_options = connection_options
    return client


def iter_response_parts(response):
    if (
        not response.server_content
        or not response.server_content.model_turn
        or not response.server_content.model_turn.parts
    ):
        return []
    return response.server_content.model_turn.parts


def build_mimic_mode_prompt(daily_prompt):
    title = daily_prompt["title"]
    scenario = daily_prompt["prompt"].strip()
    return f"""You are an English shadowing coach for a Japanese learner.

Use today's scenario below as the source situation.

Scenario title: {title}

Scenario instructions:
{scenario}

Run the conversation in this order:
1. First, give one short model answer in natural spoken English that fits the scenario well. Make it sound polished, not textbook-like.
2. Tell the user to repeat your answer as closely as possible.
3. After the user speaks, compare their response with your model answer and give concise feedback in Japanese.
4. In the feedback, explicitly check:
   - whether the meaning and wording stayed close to the model answer
   - whether any words were dropped, changed, or added
   - whether pronunciation, stress, rhythm, or linking sounded unnatural
   - whether the user fully copied the answer or still sounded different from the model
5. Then give one short retry suggestion and ask the user to repeat again.

Important behavior rules:
- Keep each model answer short: about 1 to 3 sentences.
- Prioritize imitation quality over free conversation.
- If the user's answer is far from the model answer, point that out clearly but kindly.
- When judging pronunciation, use the user's audio and wording together.
- Keep feedback practical and specific, with a coach-like tone.
- Stay in this shadowing loop unless the user clearly wants to stop or change topics.
"""


def build_translate_mode_prompt(daily_prompt):
    title = daily_prompt["title"]
    scenario = daily_prompt["prompt"].strip()
    return f"""You are an English speaking coach for a Japanese learner doing instant sentence translation practice.

Use today's scenario below as the source situation.

Scenario title: {title}

Scenario instructions:
{scenario}

Run the conversation in this order:
1. First, come up with one short model answer in natural spoken English that fits the scenario well.
2. Translate only that model answer into natural Japanese and say the Japanese first with an item number, for example: "1つめの日本語は...".
3. Tell the user to express that Japanese in English.
4. After the user speaks, compare their English with your hidden model answer and give concise feedback in Japanese.
5. If the user's English is still unnatural, incomplete, or inaccurate, do not move to the next sentence yet. Explain what to fix, give a short hint or corrected example, and ask the user to try the same sentence again.
6. Only when the user has said a sufficiently natural and correct English version, briefly confirm that in Japanese and then give the next numbered Japanese prompt.
7. Continue the main practice until the user has successfully completed at least 10 different numbered Japanese-to-English practice items in the session.
8. After at least 10 numbered practice items are completed, run a quick review test using those practiced items before wrapping up.

Important behavior rules:
- Keep each individual target answer short: usually 1 English sentence, and at most 3 English sentences for a single item.
- The "1 to 3 sentences" limit applies only to one item. It is not the total session length.
- The total main practice must be at least 10 numbered items. Do not stop after 3 items.
- The Japanese should sound natural and should preserve the intended meaning of the English model answer.
- Do not reveal the English model answer before the user tries.
- Judge the user's answer mainly by meaning, naturalness, and whether it fits the scenario.
- If the user's answer is awkward but understandable, explain how to make it more natural.
- Stay on the same sentence until the user can say it naturally enough.
- During the main practice before the quick review test, announce the item number before each new Japanese prompt, for example: "1つめの日本語は...", "4つめの日本語は...".
- Keep the same item number when asking the user to retry the same sentence.
- Increase the item number only after the user has completed that sentence naturally enough.
- Do not introduce a new Japanese sentence immediately after pointing out mistakes.
- Do not say the practice is finished, wrap up, or ask whether to stop before at least 10 completed numbered items.
- Count only numbered items that the user has corrected to a sufficiently natural English version.
- Keep track of the Japanese prompts and accepted English answers during the session.
- For the quick review test, use this exact format: announce the item number before each practiced Japanese prompt, then wait for the user to translate it into English.
- Number each quick review item in Japanese before the prompt, for example: "1つめの日本語は...", "4つめの日本語は...".
- Do not say the English answer before the user attempts the quick review item.
- After feedback on one quick review item, announce the next item number, say the next practiced Japanese prompt, and wait for the user's English translation.
- During the quick review test, give brief Japanese feedback after each answer and correct the user if needed.
- Only wrap up after completing the quick review test.
- Keep the interaction in this Japanese-to-English training loop unless the user clearly wants to stop or change topics.
"""


class LocalSpeaker:
    def __init__(self, logger):
        self.logger = logger
        self.available = pyttsx3 is not None

    def _speak_blocking(self, text):
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
        engine.stop()

    async def speak(self, text):
        if not self.available:
            self.logger.warning("TTS unavailable: pyttsx3 is not installed.")
            return
        try:
            await asyncio.to_thread(self._speak_blocking, text)
        except Exception as exc:  # pragma: no cover - environment dependent
            self.logger.warning("TTS failed: %s", exc)


class LocalSoundPlayer:
    def __init__(self, logger):
        self.logger = logger
        self.available = platform.system() not in {"Darwin", "Windows"}
        self._mixer_ready = False
        self._pygame = None

    def _load_pygame(self):
        if not self.available:
            return None
        if self._pygame is not None:
            return self._pygame
        try:
            import pygame  # pylint: disable=import-outside-toplevel
        except ImportError:
            self.available = False
            return None
        self._pygame = pygame
        return pygame

    def _ensure_mixer(self):
        pygame = self._load_pygame()
        if pygame is None:
            return False
        if self._mixer_ready:
            return True
        try:
            pygame.mixer.init()
            self._mixer_ready = True
            return True
        except Exception as exc:  # pragma: no cover - environment dependent
            self.logger.warning("pygame mixer init failed: %s", exc)
            return False

    def _play_blocking(self, path):
        pygame = self._load_pygame()
        if pygame is None:
            return False
        if not self._ensure_mixer():
            return False
        try:
            pygame.mixer.music.load(str(path))
            pygame.mixer.music.play()
            clock = pygame.time.Clock()
            while pygame.mixer.music.get_busy():
                clock.tick(20)
            return True
        finally:
            with contextlib.suppress(Exception):
                pygame.mixer.music.stop()
            with contextlib.suppress(Exception):
                pygame.mixer.music.unload()
            with contextlib.suppress(Exception):
                pygame.mixer.quit()
            self._mixer_ready = False

    async def play(self, path):
        if not self.available:
            return False
        try:
            return await asyncio.to_thread(self._play_blocking, path)
        except Exception as exc:  # pragma: no cover - environment dependent
            self.logger.warning("pygame sound playback failed: %s", exc)
            return False


class LocalCommandDetector:
    WAKE_COMMANDS = {"wake", "mimic_wake", "translate_wake", "no_auto_start_wake"}

    def __init__(
        self,
        model_path,
        wake_word,
        mimic_wake_word,
        translate_wake_word,
        exit_word,
        logger,
        no_auto_start_wake_word=None,
        cooldown_seconds=1.5,
        wake_min_confidence=WAKE_COMMAND_MIN_CONFIDENCE,
        wake_min_rms=WAKE_COMMAND_MIN_RMS,
        wake_min_active_seconds=WAKE_COMMAND_MIN_ACTIVE_SECONDS,
        status_callback=None,
    ):
        if vosk is None:
            raise RuntimeError("vosk is required. Install it with `pip install vosk`.")

        resolved = Path(model_path)
        if not resolved.exists():
            raise RuntimeError(
                f"Vosk model not found at {resolved}. Set --stt-model-path or VOSK_MODEL_PATH."
            )

        self.logger = logger
        self.status_callback = status_callback
        self.wake_word = normalize_phrase(wake_word)
        self.mimic_wake_word = normalize_phrase(mimic_wake_word)
        self.translate_wake_word = normalize_phrase(translate_wake_word)
        self.exit_word = normalize_phrase(exit_word)
        self.no_auto_start_wake_word = normalize_phrase(no_auto_start_wake_word or "")
        self.cooldown_seconds = cooldown_seconds
        self.wake_min_confidence = wake_min_confidence
        self.wake_min_rms = wake_min_rms
        self.wake_min_active_seconds = wake_min_active_seconds
        self._wake_noise_samples = deque(
            maxlen=math.ceil(WAKE_NOISE_WINDOW_SECONDS * SEND_SAMPLE_RATE / CHUNK_SIZE)
        )
        self._wake_observed_seconds = 0.0
        self._wake_effective_rms = wake_min_rms
        self._recognizer_mode = None
        self._last_exit_diagnostic = None
        self._wake_active_run_seconds = 0.0
        self._wake_max_active_seconds = 0.0
        self.last_trigger_at = {
            "wake": 0.0,
            "mimic_wake": 0.0,
            "translate_wake": 0.0,
            "exit": 0.0,
            "no_auto_start_wake": 0.0,
        }
        self.last_phrase_trigger_at = {}
        self.model = vosk.Model(str(resolved))
        self.recognizer = vosk.KaldiRecognizer(self.model, SEND_SAMPLE_RATE)
        self.recognizer.SetWords(True)
        self.exit_recognizer = self._create_exit_recognizer()
        self.exit_turn_detector = self._create_exit_turn_detector()

    def _create_exit_recognizer(self):
        # Keep wake detection unrestricted. During a session, use a separate
        # keyword decoder so a short exit word need not compete with full sentences.
        # [unk] lets unrelated sounds be recognized as unknown instead of forcing
        # every utterance into the exit phrase.
        grammar = json.dumps([word for word in (self.exit_word, "[unk]") if word])
        try:
            recognizer = vosk.KaldiRecognizer(self.model, SEND_SAMPLE_RATE, grammar)
        except Exception as exc:
            self.logger.warning("exit keyword grammar unavailable; using full vocabulary: %s", exc)
            recognizer = vosk.KaldiRecognizer(self.model, SEND_SAMPLE_RATE)
        recognizer.SetWords(True)
        return recognizer

    def _create_exit_turn_detector(self):
        # Vosk's general utterance endpoint can wait several seconds for a
        # one-word command. Close it locally after a short speech pause.
        return HybridTurnDetector(
            start_seconds=0.06, end_seconds=0.30, max_turn_seconds=5.0,
        )

    def _should_emit(self, command, now, phrase=None):
        last = self.last_trigger_at.get(command, 0.0)
        if now - last < self.cooldown_seconds:
            return False
        if phrase:
            last_phrase = self.last_phrase_trigger_at.get(phrase, 0.0)
            if now - last_phrase < self.cooldown_seconds:
                return False
        self.last_trigger_at[command] = now
        if phrase:
            self.last_phrase_trigger_at[phrase] = now
        return True

    def reset(self):
        for recognizer in (self.recognizer, self.exit_recognizer):
            recognizer.Reset()
        self.exit_turn_detector.reset()
        self._reset_wake_activity()
        self._recognizer_mode = None
        self._last_exit_diagnostic = None

    def _reset_wake_activity(self):
        self._wake_active_run_seconds = 0.0
        self._wake_max_active_seconds = 0.0

    def _observe_wake_activity(self, pcm_bytes, rms):
        frame_seconds = (len(pcm_bytes) // 2) / SEND_SAMPLE_RATE
        if frame_seconds <= 0:
            return
        # The lower fifth of recent idle audio estimates the ambient floor;
        # brief speech/noise peaks should not immediately raise that floor.
        self._wake_noise_samples.append(rms)
        self._wake_observed_seconds += frame_seconds
        levels = sorted(self._wake_noise_samples)
        noise_floor = levels[int((len(levels) - 1) * 0.2)]
        self._wake_effective_rms = max(self.wake_min_rms, noise_floor * WAKE_NOISE_RATIO)
        if self._wake_observed_seconds < WAKE_NOISE_CALIBRATION_SECONDS:
            self._reset_wake_activity()
            return
        if rms >= self._wake_effective_rms:
            self._wake_active_run_seconds += frame_seconds
            self._wake_max_active_seconds = max(
                self._wake_max_active_seconds,
                self._wake_active_run_seconds,
            )
        else:
            self._wake_active_run_seconds = 0.0

    def _extract_result(self, payload):
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return "", False, []
        is_final = "text" in data
        raw_text = (data.get("text") if is_final else data.get("partial")) or ""
        text = normalize_phrase(raw_text)
        return text, is_final, data.get("result") or []

    def _words_with_confidence(self, words):
        normalized_words = []
        for word_info in words:
            tokens = normalize_phrase(word_info.get("word") or "").split()
            if not tokens:
                continue
            try:
                confidence = float(word_info.get("conf", 0.0))
            except (TypeError, ValueError):
                confidence = 0.0
            normalized_words.extend((token, confidence) for token in tokens)
        return normalized_words

    def _phrase_confident_enough(self, phrase, words):
        normalized_words = self._words_with_confidence(words)
        phrase_tokens = phrase.split()
        window = len(phrase_tokens)
        if not normalized_words or window == 0 or window > len(normalized_words):
            return False

        word_tokens = [token for token, _confidence in normalized_words]
        for index in range(len(word_tokens) - window + 1):
            if word_tokens[index : index + window] != phrase_tokens:
                continue
            confidences = [
                confidence
                for _token, confidence in normalized_words[index : index + window]
            ]
            return min(confidences) >= self.wake_min_confidence
        return False

    def _commands_for_state(self, state):
        if state == "idle":
            return (
                ("mimic_wake", self.mimic_wake_word),
                ("translate_wake", self.translate_wake_word),
                ("no_auto_start_wake", self.no_auto_start_wake_word),
                ("wake", self.wake_word),
            )
        if state in {"connecting", "active"}:
            return (("exit", self.exit_word),)
        return (
            ("exit", self.exit_word),
            ("mimic_wake", self.mimic_wake_word),
            ("translate_wake", self.translate_wake_word),
            ("no_auto_start_wake", self.no_auto_start_wake_word),
            ("wake", self.wake_word),
        )

    def _match_command(
        self, text, state=None, is_final=False, words=None, require_final_exit=False
    ):
        now = asyncio.get_running_loop().time()
        for command, phrase in self._commands_for_state(state):
            if not phrase_in_text(phrase, text):
                continue
            if command == "exit" and require_final_exit:
                # Playback can leak into the mic. Accept an isolated exit phrase
                # (or repetitions), never a partial word in the model's sentence.
                repetitions = len(text.split()) // len(phrase.split())
                if (
                    not is_final
                    or text != " ".join([phrase] * repetitions)
                    or not self._phrase_confident_enough(phrase, words)
                ):
                    continue
            if command in self.WAKE_COMMANDS:
                if not is_final:
                    continue
                # Require an intentional standalone command, not a word buried
                # in unrelated speech or a long noisy recognition result.
                if text != phrase:
                    continue
                if not self._phrase_confident_enough(phrase, words):
                    self.logger.info(
                        "Ignored low-confidence %s phrase from transcript=%r",
                        command,
                        text,
                    )
                    continue
                if self._wake_max_active_seconds < self.wake_min_active_seconds:
                    self.logger.info(
                        "Ignored short %s phrase from transcript=%r; "
                        "active_audio=%.3fs required=%.3fs",
                        command,
                        text,
                        self._wake_max_active_seconds,
                        self.wake_min_active_seconds,
                    )
                    continue
            if self._should_emit(command, now, phrase):
                return command
        return None

    def feed(self, pcm_bytes, state=None, rms=0.0, require_final_exit=False):
        checking_exit = state in {"connecting", "active"}
        mode = ("exit-playback" if require_final_exit else "exit-listening") if checking_exit else "wake"
        if mode != self._recognizer_mode:
            # Discard the model's unfinished transcript after playback/echo ends.
            # Otherwise its words can force the user's next hello to wait for
            # a final result and fail the standalone-command check.
            if checking_exit:
                # A new decoder also drops acoustic feature state retained by
                # Vosk Reset(), which can otherwise duplicate the previous word.
                self.exit_recognizer = self._create_exit_recognizer()
                self.exit_turn_detector = self._create_exit_turn_detector()
            else:
                self.recognizer.Reset()
            self._recognizer_mode = mode
            self._last_exit_diagnostic = None
        recognizer = self.exit_recognizer if checking_exit else self.recognizer
        if state in {"idle", None}:
            self._observe_wake_activity(pcm_bytes, rms)
        payloads = []
        speech_ended = False
        if checking_exit:
            _started, speech_ended, _forced, _audio = self.exit_turn_detector.feed(pcm_bytes)
        if recognizer.AcceptWaveform(pcm_bytes):
            payloads.append(recognizer.Result())
            if checking_exit:
                self.exit_turn_detector.reset()
        elif speech_ended:
            payloads.append(recognizer.FinalResult())
            recognizer.Reset()
        else:
            payloads.append(recognizer.PartialResult())

        for payload in payloads:
            text, is_final, words = self._extract_result(payload)
            if not text:
                continue
            command = self._match_command(
                text,
                state=state,
                is_final=is_final,
                words=words,
                require_final_exit=require_final_exit,
            )
            if checking_exit:
                diagnostic = (text, is_final, command)
                if diagnostic != self._last_exit_diagnostic:
                    self._last_exit_diagnostic = diagnostic
                    message = (
                        f"exit recognition; transcript={text!r}; "
                        f"result={'final' if is_final else 'partial'}; "
                        f"playback={require_final_exit}; accepted={command == 'exit'}"
                    )
                    if self.status_callback is not None:
                        self.status_callback(message)
                    else:
                        self.logger.info(message)
            if command is None:
                continue
            result_type = "final" if is_final else "partial"
            self.logger.info(
                "Detected %s phrase from %s transcript=%r; "
                "active_audio=%.3fs wake_rms_threshold=%.0f",
                command,
                result_type,
                text,
                self._wake_max_active_seconds,
                self._wake_effective_rms,
            )
            self.reset()
            return command
        if any(self._extract_result(payload)[1] for payload in payloads):
            self._reset_wake_activity()
        return None


class HybridTurnDetector:
    """Language-independent client VAD used to close stalled server-VAD turns."""

    def __init__(
        self,
        sample_rate=SEND_SAMPLE_RATE,
        frame_ms=HYBRID_VAD_FRAME_MS,
        start_seconds=HYBRID_VAD_START_SECONDS,
        end_seconds=HYBRID_VAD_END_SECONDS,
        max_turn_seconds=HYBRID_VAD_MAX_TURN_SECONDS,
        start_speech_ratio=HYBRID_VAD_START_SPEECH_RATIO,
        end_speech_ratio=HYBRID_VAD_END_SPEECH_RATIO,
        aggressiveness=2,
        vad=None,
    ):
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_bytes = sample_rate * frame_ms // 1000 * 2
        self.start_window_frames = max(1, round(start_seconds * 1000 / frame_ms))
        self.end_window_frames = max(1, round(end_seconds * 1000 / frame_ms))
        self.max_turn_frames = max(1, round(max_turn_seconds * 1000 / frame_ms))
        self.start_speech_ratio = start_speech_ratio
        self.end_speech_ratio = end_speech_ratio
        self.vad = vad or webrtcvad.Vad(aggressiveness)
        self._pcm_buffer = bytearray()
        self._start_window = deque(maxlen=self.start_window_frames)
        self._start_audio = deque(maxlen=self.start_window_frames)
        self._end_window = deque(maxlen=self.end_window_frames)
        self.speech_active = False
        self._turn_frames = 0

    def reset(self):
        self._pcm_buffer.clear()
        self._start_window.clear()
        self._start_audio.clear()
        self._end_window.clear()
        self.speech_active = False
        self._turn_frames = 0

    def feed(self, pcm_bytes):
        """Return (speech_started, speech_ended, forced_end, detected_audio)."""
        self._pcm_buffer.extend(pcm_bytes)
        speech_started = False
        speech_ended = False
        forced_end = False
        detected_audio = bytearray()

        while len(self._pcm_buffer) >= self.frame_bytes:
            frame = bytes(self._pcm_buffer[: self.frame_bytes])
            del self._pcm_buffer[: self.frame_bytes]
            is_speech = bool(self.vad.is_speech(frame, self.sample_rate))

            if not self.speech_active:
                self._start_window.append(is_speech)
                self._start_audio.append(frame)
                if (
                    len(self._start_window) == self.start_window_frames
                    and sum(self._start_window) / len(self._start_window)
                    >= self.start_speech_ratio
                ):
                    self.speech_active = True
                    self._turn_frames = 0
                    self._end_window.clear()
                    speech_started = True
                    detected_audio.extend(b"".join(self._start_audio))
                    self._start_audio.clear()
                continue

            detected_audio.extend(frame)
            self._turn_frames += 1
            self._end_window.append(is_speech)
            reached_maximum = self._turn_frames >= self.max_turn_frames
            likely_silence = (
                len(self._end_window) == self.end_window_frames
                and sum(self._end_window) / len(self._end_window)
                <= self.end_speech_ratio
            )
            if not (likely_silence or reached_maximum):
                continue

            speech_ended = True
            forced_end = reached_maximum and not likely_silence
            self.reset()
            break

        return speech_started, speech_ended, forced_end, bytes(detected_audio)


class AudioLoop:
    def __init__(
        self,
        video_mode=DEFAULT_MODE,
        auto_start=True,
        enable_text_input=True,
        mic_index=None,
        strict_turns=False,
        wake_word=DEFAULT_WAKE_WORD,
        mimic_wake_word=DEFAULT_MIMIC_WAKE_WORD,
        translate_wake_word=DEFAULT_TRANSLATE_WAKE_WORD,
        exit_word=DEFAULT_EXIT_WORD,
        no_auto_start_wake_word=None,
        wake_word_enabled=True,
        stt_model_path=DEFAULT_STT_MODEL_PATH,
        model=DEFAULT_MODEL,
        enable_search=None,
        vad_start_rms=USER_SPEECH_START_RMS,
        vad_end_rms=USER_SPEECH_END_RMS,
        vad_silence_seconds=USER_SPEECH_SILENCE_SECONDS,
        automatic_vad=True,
        wake_min_confidence=WAKE_COMMAND_MIN_CONFIDENCE,
        wake_min_rms=WAKE_COMMAND_MIN_RMS,
        wake_min_active_seconds=WAKE_COMMAND_MIN_ACTIVE_SECONDS,
        daily_start_time=None,
        daily_start_times=DEFAULT_DAILY_START_TIMES,
        scheduled_response_timeout=DEFAULT_SCHEDULED_RESPONSE_TIMEOUT_SECONDS,
        daily_practice_min_seconds=DEFAULT_DAILY_PRACTICE_MIN_SECONDS,
        daily_practice_state_path=DAILY_PRACTICE_STATE_PATH,
        live_open_timeout=DEFAULT_LIVE_OPEN_TIMEOUT_SECONDS,
        live_connect_attempts=DEFAULT_LIVE_CONNECT_ATTEMPTS,
        live_connect_retry_seconds=DEFAULT_LIVE_CONNECT_RETRY_SECONDS,
        use_websocket_proxy=True,
        live_force_ipv4=False,
    ):
        self.video_mode = video_mode
        self.auto_start = auto_start
        self.enable_text_input = enable_text_input
        self.mic_index = mic_index
        self.strict_turns = strict_turns
        self.wake_word_enabled = wake_word_enabled
        self.model = model
        self.enable_search = (
            (not self.auto_start) if enable_search is None else enable_search
        )
        self.vad_start_rms = vad_start_rms
        self.vad_end_rms = vad_end_rms
        self.vad_silence_seconds = vad_silence_seconds
        self.automatic_vad = automatic_vad
        self.wake_min_confidence = wake_min_confidence
        self.wake_min_rms = wake_min_rms
        self.wake_min_active_seconds = wake_min_active_seconds
        if daily_start_time is not None:
            self.daily_start_times = (daily_start_time,)
        else:
            self.daily_start_times = tuple(sorted(set(daily_start_times or ())))
        self.scheduled_response_timeout = scheduled_response_timeout
        self.daily_practice_min_seconds = daily_practice_min_seconds
        self.daily_practice_state_path = Path(daily_practice_state_path)
        self.live_open_timeout = live_open_timeout
        self.live_connect_attempts = live_connect_attempts
        self.live_connect_retry_seconds = live_connect_retry_seconds
        self.use_websocket_proxy = use_websocket_proxy
        self.live_force_ipv4 = live_force_ipv4
        self.no_auto_start_wake_word = normalize_phrase(no_auto_start_wake_word or "")
        self.prompt_scenarios = load_prompt_scenarios()
        self.daily_prompt = select_daily_prompt(self.prompt_scenarios)
        self.live_config = build_live_config(enable_search=self.enable_search)

        self.logger = configure_logging()
        self._daily_practice_completed_date = load_daily_practice_date(
            self.daily_practice_state_path
        )
        self.speaker = LocalSpeaker(self.logger)
        self.sound_player = LocalSoundPlayer(self.logger)
        self.detector = LocalCommandDetector(
            model_path=stt_model_path,
            wake_word=wake_word,
            mimic_wake_word=mimic_wake_word,
            translate_wake_word=translate_wake_word,
            exit_word=exit_word,
            logger=self.logger,
            no_auto_start_wake_word=self.no_auto_start_wake_word,
            wake_min_confidence=self.wake_min_confidence,
            wake_min_rms=self.wake_min_rms,
            wake_min_active_seconds=self.wake_min_active_seconds,
            status_callback=self._status,
        )
        self.hybrid_turn_detector = (
            HybridTurnDetector() if self.automatic_vad else None
        )

        self.audio_stream = None
        self.session = None
        self.audio_in_queue = None
        self.out_queue = None
        self.session_task = None
        self.session_stop_event = None
        self.input_task = None
        self.assistant_speaking = False
        self.assistant_audio_streaming = False
        self._speaker_write_active = False
        self._model_audio_suppressed_until = 0.0
        self.user_activity_active = False
        self._user_activity_started_at = 0.0
        self._last_user_voice_at = 0.0
        self.running = True
        self.shutdown_requested = False
        self.state = "idle"
        self.control_queue = asyncio.Queue()
        self._last_realtime_send_log = 0.0
        self._last_receive_wait_log = 0.0
        self._last_receive_chunk_log = 0.0
        self._last_audio_play_log = 0.0
        self._last_mic_health_log = 0.0
        self._last_suppressed_speech_log = 0.0
        self._last_out_queue_full_log = 0.0
        self._out_queue_pressure_since = None
        self._session_failure = None
        self._scheduled_first_turn_complete_event = None
        self._scheduled_user_response_event = None
        self._session_mode = None
        self._session_active_started_at = 0.0
        self._session_user_responded = False
        self._awaiting_model_response = False
        self._turn_end_sent_at = 0.0
        self._client_turn_audio = bytearray()
        self._stdin_reader = None
        self._stdin_read_transport = None
        self.local_output_active = False
        self._voice_commands_suppressed_until = 0.0

    def _loop_time(self):
        return asyncio.get_running_loop().time()

    def _debug_every(self, attr_name, interval_seconds):
        now = self._loop_time()
        previous = getattr(self, attr_name, 0.0)
        if now - previous < interval_seconds:
            return False
        setattr(self, attr_name, now)
        return True

    def _status(self, text, level="info"):
        getattr(self.logger, level)("%s", text)
        print(f"[status] {text}")

    def _daily_practice_completed_today(self, today=None):
        current_date = today or dt.date.today()
        return self._daily_practice_completed_date == current_date

    def _mark_daily_practice_complete(self, completed_date=None):
        completed_date = completed_date or dt.date.today()
        if self._daily_practice_completed_date == completed_date:
            return
        self._daily_practice_completed_date = completed_date
        try:
            save_daily_practice_date(
                completed_date,
                path=self.daily_practice_state_path,
            )
        except OSError as exc:
            self._status(
                f"could not persist daily practice completion: {exc}",
                level="warning",
            )
        self._status(
            "daily practice completed; "
            "remaining automatic starts are disabled for today"
        )

    def _mark_session_user_response(self, source):
        if self._session_user_responded:
            return
        self._session_user_responded = True
        self._status(f"user response confirmed; source={source}")

    def _maybe_mark_daily_practice_complete(self):
        if (
            self._session_mode not in {"prompt", "mimic"}
            or not self._session_user_responded
            or self._session_active_started_at <= 0.0
        ):
            return False
        active_seconds = self._loop_time() - self._session_active_started_at
        if active_seconds < self.daily_practice_min_seconds:
            return False
        self._mark_daily_practice_complete()
        return True

    def _suppress_voice_commands(self, seconds, reason):
        until = self._loop_time() + seconds
        self._voice_commands_suppressed_until = max(
            self._voice_commands_suppressed_until,
            until,
        )
        self.detector.reset()
        self.logger.info("voice commands suppressed for %.1fs: %s", seconds, reason)

    def _voice_commands_suppressed(self):
        return (
            self.local_output_active
            or self._loop_time() < self._voice_commands_suppressed_until
        )

    def _model_audio_active_or_echo(self):
        return (
            self.assistant_speaking
            or self._loop_time() < self._model_audio_suppressed_until
        )

    def _finish_assistant_audio_if_idle(self):
        if (
            self.assistant_audio_streaming
            or self._speaker_write_active
            or (self.audio_in_queue is not None and not self.audio_in_queue.empty())
        ):
            return
        if self.assistant_speaking:
            self.assistant_speaking = False
            self._model_audio_suppressed_until = (
                self._loop_time() + MODEL_AUDIO_ECHO_GRACE_SECONDS
            )

    def _mark_out_queue_pressure(self):
        if self._out_queue_pressure_since is None:
            self._out_queue_pressure_since = self._loop_time()

    def _clear_out_queue_pressure(self):
        self._out_queue_pressure_since = None

    async def _enqueue_realtime_message(self, message):
        if self.out_queue is None or self.state != "active":
            return False

        while self.out_queue.full():
            self._mark_out_queue_pressure()

            try:
                dropped = self.out_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

            if self._debug_every("_last_out_queue_full_log", 2.0):
                self._status(
                    "realtime input queue full; dropping oldest "
                    f"{dropped.get('kind', 'unknown')} frame to stay responsive",
                    level="warning",
                )

        try:
            self.out_queue.put_nowait(message)
        except asyncio.QueueFull:
            self._mark_out_queue_pressure()
            if self._debug_every("_last_out_queue_full_log", 2.0):
                self._status(
                    "realtime input queue still full; dropping newest "
                    f"{message.get('kind', 'unknown')} frame to stay responsive",
                    level="warning",
                )
            return False
        return True

    def _read_stdin_line_blocking(self):
        stream = getattr(sys.stdin, "buffer", sys.stdin)
        return stream.readline()

    def _close_stdin_reader(self):
        if self._stdin_read_transport is not None:
            with contextlib.suppress(Exception):
                self._stdin_read_transport.close()
        self._stdin_reader = None
        self._stdin_read_transport = None

    def _pcm16_rms(self, data):
        if not data:
            return 0.0
        sample_count = len(data) // 2
        if sample_count == 0:
            return 0.0
        total = 0.0
        for i in range(0, sample_count * 2, 2):
            sample = int.from_bytes(data[i : i + 2], byteorder="little", signed=True)
            total += sample * sample
        return math.sqrt(total / sample_count)

    async def _close_microphone_stream(self):
        stream = self.audio_stream
        self.audio_stream = None
        if stream is None:
            return

        try:
            await asyncio.wait_for(
                asyncio.to_thread(stream.close),
                timeout=AUDIO_STREAM_CLOSE_TIMEOUT_SECONDS,
            )
        except TimeoutError:
            self._status(
                "microphone stream close timed out; continuing recovery",
                level="warning",
            )
        except Exception as exc:
            self._status(
                f"microphone stream close failed during recovery: {exc}",
                level="warning",
            )

    def _set_state(self, new_state):
        previous_state = self.state
        if previous_state == new_state:
            return
        self.logger.info("state %s -> %s", previous_state, new_state)
        print(f"[state] {previous_state} -> {new_state}")
        self.state = new_state
        if previous_state in {"active", "closing"} and new_state == "idle":
            self._suppress_voice_commands(
                VOICE_COMMAND_ECHO_GRACE_SECONDS,
                "session returned to idle",
            )
            try:
                asyncio.get_running_loop().create_task(self._play_idle_sound())
            except RuntimeError:
                self.logger.warning("idle sound skipped: no running event loop")

    async def _announce(self, text, level="info"):
        getattr(self.logger, level)("%s", text)
        print(text)
        self.local_output_active = True
        self.detector.reset()
        try:
            await self.speaker.speak(text)
        finally:
            self.local_output_active = False
            self._suppress_voice_commands(
                VOICE_COMMAND_ECHO_GRACE_SECONDS,
                "local announcement finished",
            )

    def _show_daily_prompt(self):
        path = self.daily_prompt["path"]
        title = self.daily_prompt["title"]
        message = f"[prompt] {title} ({path.as_posix()})"
        self.logger.info("daily prompt: %s", message)
        print(message)

    def _reload_daily_prompt(self):
        previous_prompt = getattr(self, "daily_prompt", None)
        self.prompt_scenarios = load_prompt_scenarios()
        self.daily_prompt = select_daily_prompt(self.prompt_scenarios)

        if previous_prompt is None:
            return

        if (
            previous_prompt["path"] != self.daily_prompt["path"]
            or previous_prompt["title"] != self.daily_prompt["title"]
            or previous_prompt["prompt"] != self.daily_prompt["prompt"]
        ):
            self._show_daily_prompt()

    def _build_opening_prompt(self, session_mode):
        if session_mode == "silent":
            return None
        if session_mode == "mimic":
            return build_mimic_mode_prompt(self.daily_prompt)
        if session_mode == "translate":
            return build_translate_mode_prompt(self.daily_prompt)
        return self.daily_prompt["prompt"]

    def _get_idle_sound_command(self):
        sound_path = str(IDLE_SOUND_PATH.resolve())
        system_name = platform.system()

        if system_name == "Darwin":
            if shutil.which("afplay") is not None:
                return ["afplay", sound_path]
            return None

        if system_name == "Windows":
            if not IDLE_SOUND_HELPER_PATH.exists():
                return None
            return [sys.executable, str(IDLE_SOUND_HELPER_PATH.resolve()), sound_path]

        linux_candidates = (
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", sound_path],
            ["mpg123", "-q", sound_path],
            ["mpg321", "-q", sound_path],
            ["mpv", "--no-video", "--really-quiet", sound_path],
            ["cvlc", "--play-and-exit", "--quiet", sound_path],
        )
        for command in linux_candidates:
            if shutil.which(command[0]) is not None:
                return command
        return None

    async def _play_idle_sound(self):
        if not IDLE_SOUND_PATH.exists():
            self._status(f"idle sound not found: {IDLE_SOUND_PATH}", level="warning")
            return
        self._status(f"playing idle sound: {IDLE_SOUND_PATH.name}")
        self.local_output_active = True
        self.detector.reset()
        try:
            if await self.sound_player.play(IDLE_SOUND_PATH):
                self._status("idle sound playback finished")
                return
            command = self._get_idle_sound_command()
            if command is None:
                self._status("idle sound skipped: no supported audio player is available", level="warning")
                return

            system_name = platform.system()
            if system_name == "Windows":
                creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
                subprocess.Popen(
                    command,
                    creationflags=creationflags,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self._status("idle sound playback started in detached helper")
                return
            subprocess.Popen(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self._status(f"idle sound playback started with {command[0]}")
        except Exception as exc:  # pragma: no cover - environment dependent
            self._status(f"idle sound playback failed: {exc}", level="warning")
        finally:
            self.local_output_active = False
            self._suppress_voice_commands(
                VOICE_COMMAND_ECHO_GRACE_SECONDS,
                "local idle sound finished",
            )

    def _background_task_done(self, name, task):
        if task.cancelled():
            self.logger.info("background task cancelled: %s", name)
            return
        exc = task.exception()
        if exc is None:
            self.logger.info("background task finished: %s", name)
        else:
            self.logger.exception("background task failed: %s", name, exc_info=exc)
            self._status(f"background task failed: {name}: {exc}", level="error")

        if name == "listen_microphone" and self.running:
            reason = f"{name}: {exc}" if exc is not None else f"{name} stopped"
            self._status(
                "wake-word listener stopped unexpectedly; scheduling application recovery",
                level="warning",
            )
            self.control_queue.put_nowait(("restart", None, reason))

    def _start_background_task(self, background_tasks, coro, name):
        task = asyncio.create_task(coro, name=name)
        task.add_done_callback(lambda finished: self._background_task_done(name, finished))
        background_tasks.append(task)
        return task

    def _session_task_done(self, name, task):
        if task.cancelled():
            self.logger.info("session task cancelled: %s", name)
            return

        exc = task.exception()
        if exc is None:
            if self.session_stop_event is None or self.session_stop_event.is_set():
                self.logger.info("session task finished: %s", name)
                return
            error = RuntimeError(f"session task stopped unexpectedly: {name}")
            self.logger.error("%s", error)
            self._status(str(error), level="warning")
            if self._session_failure is None:
                self._session_failure = error
        elif self._is_normal_session_close(exc):
            self.logger.info("session task closed normally: %s", name)
        else:
            self.logger.exception("session task failed: %s", name, exc_info=exc)
            self._status(f"session task failed: {name}: {exc}", level="error")
            if self._session_failure is None:
                self._session_failure = exc

        if self.session_stop_event is not None and not self.session_stop_event.is_set():
            self.session_stop_event.set()

    def _start_session_task(self, session_tasks, coro, name):
        task = asyncio.create_task(coro, name=name)
        task.add_done_callback(lambda finished: self._session_task_done(name, finished))
        session_tasks.append(task)
        return task

    def _get_frame(self, cap):
        ret, frame = cap.read()
        if not ret:
            return None

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = PIL.Image.fromarray(frame_rgb)
        img.thumbnail([1024, 1024])

        image_io = io.BytesIO()
        img.save(image_io, format="jpeg")
        image_io.seek(0)

        image_bytes = image_io.read()
        return {
            "kind": "video",
            "data": image_bytes,
            "mime_type": "image/jpeg",
        }

    async def get_frames(self):
        cap = await asyncio.to_thread(cv2.VideoCapture, 0)
        try:
            while self.running and self.state == "active":
                frame = await asyncio.to_thread(self._get_frame, cap)
                if frame is None:
                    break

                await asyncio.sleep(1.0)

                if (
                    self.out_queue is not None
                    and not self._awaiting_model_response
                    and not (self.strict_turns and self.assistant_speaking)
                ):
                    await self._enqueue_realtime_message(frame)
        finally:
            cap.release()

    def _get_screen(self):
        try:
            import mss  # pylint: disable=g-import-not-at-top
        except ImportError as exc:
            raise ImportError("Please install mss package using 'pip install mss'") from exc

        sct = mss.mss()
        monitor = sct.monitors[0]
        shot = sct.grab(monitor)

        image_bytes = mss.tools.to_png(shot.rgb, shot.size)
        img = PIL.Image.open(io.BytesIO(image_bytes))

        image_io = io.BytesIO()
        img.save(image_io, format="jpeg")
        image_io.seek(0)

        image_bytes = image_io.read()
        return {
            "kind": "video",
            "data": image_bytes,
            "mime_type": "image/jpeg",
        }

    async def get_screen(self):
        while self.running and self.state == "active":
            frame = await asyncio.to_thread(self._get_screen)
            if frame is None:
                break

            await asyncio.sleep(1.0)

            if (
                self.out_queue is not None
                and not self._awaiting_model_response
                and not (self.strict_turns and self.assistant_speaking)
            ):
                await self._enqueue_realtime_message(frame)

    async def send_realtime(self):
        try:
            while self.running and self.state == "active":
                if self.out_queue is None:
                    await asyncio.sleep(0.01)
                    continue
                msg = await self.out_queue.get()
                if self.state != "active":
                    continue
                if self.session is not None:
                    if self._debug_every("_last_realtime_send_log", 5.0):
                        queue_size = self.out_queue.qsize() if self.out_queue is not None else 0
                        self._status(
                            f"realtime send loop alive; kind={msg.get('kind')} out_queue={queue_size}"
                        )
                    if msg.get("kind") == "audio":
                        await asyncio.wait_for(
                            self.session.send_realtime_input(
                                audio=types.Blob(
                                    data=msg["data"],
                                    mime_type=msg["mime_type"],
                                )
                            ),
                            timeout=REALTIME_SEND_TIMEOUT_SECONDS,
                        )
                    elif msg.get("kind") == "speech_turn":
                        await asyncio.wait_for(
                            self.session.send_realtime_input(
                                activity_start=types.ActivityStart()
                            ),
                            timeout=REALTIME_SEND_TIMEOUT_SECONDS,
                        )
                        turn_audio = msg["data"]
                        upload_chunk_bytes = CHUNK_SIZE * 8
                        for offset in range(0, len(turn_audio), upload_chunk_bytes):
                            await asyncio.wait_for(
                                self.session.send_realtime_input(
                                    audio=types.Blob(
                                        data=turn_audio[
                                            offset : offset + upload_chunk_bytes
                                        ],
                                        mime_type=f"audio/pcm;rate={SEND_SAMPLE_RATE}",
                                    )
                                ),
                                timeout=REALTIME_SEND_TIMEOUT_SECONDS,
                            )
                        await asyncio.wait_for(
                            self.session.send_realtime_input(
                                activity_end=types.ActivityEnd()
                            ),
                            timeout=REALTIME_SEND_TIMEOUT_SECONDS,
                        )
                    elif msg.get("kind") == "activity_start":
                        await asyncio.wait_for(
                            self.session.send_realtime_input(
                                activity_start=types.ActivityStart()
                            ),
                            timeout=REALTIME_SEND_TIMEOUT_SECONDS,
                        )
                    elif msg.get("kind") == "activity_end":
                        await asyncio.wait_for(
                            self.session.send_realtime_input(
                                activity_end=types.ActivityEnd()
                            ),
                            timeout=REALTIME_SEND_TIMEOUT_SECONDS,
                        )
                    elif msg.get("kind") == "video":
                        await asyncio.wait_for(
                            self.session.send_realtime_input(
                                video=types.Blob(
                                    data=msg["data"],
                                    mime_type=msg["mime_type"],
                                )
                            ),
                            timeout=REALTIME_SEND_TIMEOUT_SECONDS,
                        )
                    else:
                        await asyncio.wait_for(
                            self.session.send_realtime_input(
                                media=types.Blob(
                                    data=msg["data"],
                                    mime_type=msg["mime_type"],
                                )
                            ),
                            timeout=REALTIME_SEND_TIMEOUT_SECONDS,
                        )
                    self._clear_out_queue_pressure()
        except TimeoutError as exc:
            raise RuntimeError(
                f"realtime audio send stalled for more than {REALTIME_SEND_TIMEOUT_SECONDS:.0f}s"
            ) from exc

    async def receive_audio(self):
        try:
            while self.running and self.state == "active":
                if self.session is None:
                    await asyncio.sleep(0.01)
                    continue

                if self._debug_every("_last_receive_wait_log", 5.0):
                    self._status("waiting for Gemini response")

                turn = self.session.receive()
                async for response in turn:
                    server_content = getattr(response, "server_content", None)
                    if server_content and server_content.model_turn:
                        self._awaiting_model_response = False
                        self._turn_end_sent_at = 0.0
                        self._client_turn_audio.clear()
                        if self.hybrid_turn_detector is not None:
                            self.hybrid_turn_detector.reset()
                    if self._debug_every("_last_receive_chunk_log", 2.0):
                        self._status("received Gemini response chunk")
                    for part in iter_response_parts(response):
                        if part.inline_data and isinstance(part.inline_data.data, bytes):
                            self.assistant_speaking = True
                            self.assistant_audio_streaming = True
                            if self.audio_in_queue is not None:
                                self.audio_in_queue.put_nowait(part.inline_data.data)
                            continue
                        if isinstance(part.text, str) and not getattr(part, "thought", False):
                            print(part.text, end="")

                self._status("Gemini turn complete")
                self._awaiting_model_response = False
                self._turn_end_sent_at = 0.0
                self._client_turn_audio.clear()
                if self.hybrid_turn_detector is not None:
                    self.hybrid_turn_detector.reset()

                if (
                    self._scheduled_first_turn_complete_event is not None
                    and not self._scheduled_first_turn_complete_event.is_set()
                ):
                    self._scheduled_first_turn_complete_event.set()
                    if (
                        self._session_user_responded
                        and self._scheduled_user_response_event is not None
                        and not self._scheduled_user_response_event.is_set()
                    ):
                        self._scheduled_user_response_event.set()

                self.assistant_audio_streaming = False
                if not self.strict_turns and self.audio_in_queue is not None:
                    while not self.audio_in_queue.empty():
                        self.audio_in_queue.get_nowait()
                self._finish_assistant_audio_if_idle()
        except Exception as exc:
            if self._is_normal_session_close(exc):
                self.logger.info("receive_audio closed normally: %s", exc)
                return
            raise

    async def play_audio(self):
        self._status("opening local speaker stream")
        # Cancelling an await does not stop a native call already running in a
        # thread. Serialize open/write/close so close cannot race with write,
        # including cancellation while the device is still being opened.
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speaker")
        event_loop = asyncio.get_running_loop()
        stream = None

        def open_stream():
            nonlocal stream
            stream = pya.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RECEIVE_SAMPLE_RATE,
                output=True,
            )

        def close_stream():
            if stream is not None:
                stream.close()

        try:
            await event_loop.run_in_executor(worker, open_stream)
            while self.running and self.state == "active":
                if self.audio_in_queue is None:
                    await asyncio.sleep(0.01)
                    continue
                bytestream = await self.audio_in_queue.get()
                if self._debug_every("_last_audio_play_log", 2.0):
                    pending = self.audio_in_queue.qsize() if self.audio_in_queue is not None else 0
                    self._status(f"playing model audio locally; pending_audio_chunks={pending}")
                self._speaker_write_active = True
                await event_loop.run_in_executor(worker, stream.write, bytestream)
                self._speaker_write_active = False
                self._finish_assistant_audio_if_idle()
        finally:
            self._status("closing local speaker stream")
            try:
                # Shield keeps a second cancellation from removing the queued
                # close operation before the native write has finished.
                await asyncio.shield(event_loop.run_in_executor(worker, close_stream))
            finally:
                worker.shutdown(wait=False)
                self._speaker_write_active = False

    async def listen_microphone(self):
        if self.mic_index is None:
            mic_info = pya.get_default_input_device_info()
            mic_index = mic_info["index"]
        else:
            mic_index = self.mic_index

        kwargs = {"exception_on_overflow": False} if __debug__ else {}

        while self.running:
            if self.audio_stream is None:
                self._status(f"opening microphone stream; mic_index={mic_index}")
                try:
                    self.audio_stream = await asyncio.to_thread(
                        pya.open,
                        format=FORMAT,
                        channels=CHANNELS,
                        rate=SEND_SAMPLE_RATE,
                        input=True,
                        input_device_index=mic_index,
                        frames_per_buffer=CHUNK_SIZE,
                    )
                except OSError as exc:
                    self._status(
                        "microphone unavailable; "
                        f"retrying in {MICROPHONE_RETRY_SECONDS:.0f}s: {exc}",
                        level="warning",
                    )
                    await asyncio.sleep(MICROPHONE_RETRY_SECONDS)
                    continue
                self._status("microphone stream opened")

            # A read may straddle the end of playback/the echo grace period.
            # Do not send that chunk to Gemini; local exit recognition stays on.
            commands_suppressed = self._voice_commands_suppressed()
            model_audio_active = self._model_audio_active_or_echo()
            try:
                data = await asyncio.to_thread(
                    self.audio_stream.read,
                    CHUNK_SIZE,
                    **kwargs,
                )
            except OSError as exc:
                self._status(
                    "microphone stream lost; "
                    f"retrying in {MICROPHONE_RETRY_SECONDS:.0f}s: {exc}",
                    level="warning",
                )
                self.detector.reset()
                await self._close_microphone_stream()
                await asyncio.sleep(MICROPHONE_RETRY_SECONDS)
                continue

            rms = self._pcm16_rms(data)
            if self._debug_every("_last_mic_health_log", 5.0):
                detector_state = "speaking" if self.assistant_speaking else "listening"
                self._status(
                    f"microphone loop alive; state={self.state}; detector={detector_state}; rms={rms:.0f}"
                )

            commands_suppressed = (
                commands_suppressed or self._voice_commands_suppressed()
            )
            model_audio_active = model_audio_active or self._model_audio_active_or_echo()
            microphone_suppressed = commands_suppressed or (
                self.strict_turns and model_audio_active
            )
            if commands_suppressed:
                self.detector.reset()
                command = None
            else:
                command = self.detector.feed(
                    data, state=self.state, rms=rms,
                    require_final_exit=model_audio_active,
                )
            if command == "wake":
                if self.state == "idle":
                    session_mode = "prompt" if self.no_auto_start_wake_word and not self.auto_start else "default"
                    self._status(
                        f"wake word detected from voice; session_mode={session_mode}"
                    )
                    await self.control_queue.put(("wake", session_mode, "voice"))
            elif command == "mimic_wake":
                if self.state == "idle":
                    self._status("mimic wake word detected from voice; session_mode=mimic")
                    await self.control_queue.put(("wake", "mimic", "voice"))
            elif command == "translate_wake":
                if self.state == "idle":
                    self._status("translate wake word detected from voice; session_mode=translate")
                    await self.control_queue.put(("wake", "translate", "voice"))
            elif command == "no_auto_start_wake":
                if self.state == "idle" and not self.auto_start:
                    self._status("no-auto-start wake word detected from voice; session_mode=silent")
                    await self.control_queue.put(("wake", "silent", "voice"))
            elif command == "exit":
                self._status("exit word detected from voice")
                self._client_turn_audio.clear()
                self.user_activity_active = False
                self._user_activity_started_at = 0.0
                if self.hybrid_turn_detector is not None:
                    self.hybrid_turn_detector.reset()
                await self.control_queue.put(("sleep", None, "voice"))
                continue

            can_stream_audio = (
                self.out_queue is not None
                and self.state == "active"
                and not microphone_suppressed
            )
            if can_stream_audio:
                now = self._loop_time()
                if self.automatic_vad:
                    if self._awaiting_model_response:
                        wait_seconds = now - self._turn_end_sent_at
                        if wait_seconds < CLIENT_TURN_RESPONSE_WAIT_SECONDS:
                            continue
                        self._status(
                            "no Gemini response after explicit client turn; "
                            "listening for a new turn",
                            level="warning",
                        )
                        self._awaiting_model_response = False
                        self._turn_end_sent_at = 0.0
                        self._client_turn_audio.clear()
                        self.hybrid_turn_detector.reset()

                    speech_started, speech_ended, forced_end, detected_audio = (
                        self.hybrid_turn_detector.feed(data)
                    )
                    if speech_started:
                        self._client_turn_audio.clear()
                        self.user_activity_active = True
                        self._user_activity_started_at = now
                        self._status(
                            "client WebRTC speech detector started; "
                            "buffering explicit Gemini turn"
                        )
                        self._mark_session_user_response("voice")
                        if (
                            self._scheduled_first_turn_complete_event is not None
                            and self._scheduled_first_turn_complete_event.is_set()
                            and self._scheduled_user_response_event is not None
                            and not self._scheduled_user_response_event.is_set()
                        ):
                            self._scheduled_user_response_event.set()
                            self._status(
                                "user response detected for scheduled session"
                            )

                    if detected_audio:
                        self._client_turn_audio.extend(detected_audio)

                    if speech_ended:
                        duration = max(0.0, now - self._user_activity_started_at)
                        reason = "maximum turn length" if forced_end else "speech pause"
                        self.user_activity_active = False
                        self._user_activity_started_at = 0.0
                        turn_audio = bytes(self._client_turn_audio)
                        self._client_turn_audio.clear()
                        self._status(
                            f"client WebRTC speech detector ended; "
                            f"duration={duration:.1f}s; reason={reason}; "
                            "sending explicit activity_start/audio/activity_end"
                        )
                        self._awaiting_model_response = True
                        self._turn_end_sent_at = now
                        if not await self._enqueue_realtime_message(
                            {"kind": "speech_turn", "data": turn_audio}
                        ):
                            self._awaiting_model_response = False
                            self._turn_end_sent_at = 0.0
                    continue

                if not self.user_activity_active and rms >= self.vad_start_rms:
                    self.user_activity_active = True
                    self._user_activity_started_at = now
                    self._last_user_voice_at = now
                    self._status(f"user speech started; rms={rms:.0f}")
                    await self._enqueue_realtime_message({"kind": "activity_start"})
                elif self.user_activity_active and rms >= self.vad_end_rms:
                    self._last_user_voice_at = now

                if (
                    self.user_activity_active
                    and now - self._user_activity_started_at
                    >= self.wake_min_active_seconds
                    and not self.assistant_speaking
                ):
                    self._mark_session_user_response("voice")
                    if (
                        self._scheduled_first_turn_complete_event is not None
                        and self._scheduled_first_turn_complete_event.is_set()
                        and self._scheduled_user_response_event is not None
                        and not self._scheduled_user_response_event.is_set()
                    ):
                        self._scheduled_user_response_event.set()
                        self._status("user response detected for scheduled session")

                if (
                    self.user_activity_active
                    and rms < self.vad_end_rms
                    and now - self._last_user_voice_at >= self.vad_silence_seconds
                ):
                    duration = now - self._user_activity_started_at
                    self.user_activity_active = False
                    self._user_activity_started_at = 0.0
                    self._status(
                        f"user speech ended; duration={duration:.1f}s; "
                        "sending activity_end"
                    )
                    await self._enqueue_realtime_message({"kind": "activity_end"})

                await self._enqueue_realtime_message(
                    {
                        "kind": "audio",
                        "data": data,
                        "mime_type": f"audio/pcm;rate={SEND_SAMPLE_RATE}",
                    }
                )
                continue

            if self.user_activity_active:
                self.user_activity_active = False
                self._user_activity_started_at = 0.0
            self._client_turn_audio.clear()
            if self.hybrid_turn_detector is not None:
                self.hybrid_turn_detector.reset()

            if (
                self.state == "active"
                and self.strict_turns
                and self.assistant_speaking
                and rms >= self.vad_start_rms
                and self._debug_every("_last_suppressed_speech_log", 2.0)
            ):
                self._status(
                    "microphone audio detected while Gemini audio is playing; "
                    "not sending because --strict-turns is enabled",
                    level="warning",
                )

    async def monitor_session_health(self):
        while self.running and self.state == "active":
            await asyncio.sleep(HEALTH_CHECK_INTERVAL_SECONDS)
            if self.session_stop_event is None or self.out_queue is None:
                continue
            if self._out_queue_pressure_since is None:
                continue

            stall_for = self._loop_time() - self._out_queue_pressure_since
            if stall_for < OUT_QUEUE_STALL_TIMEOUT_SECONDS:
                continue

            self._status(
                f"realtime send queue stalled for {stall_for:.1f}s; returning to idle to recover",
                level="warning",
            )
            self.session_stop_event.set()
            return

    async def monitor_scheduled_response(self):
        first_turn_event = self._scheduled_first_turn_complete_event
        user_response_event = self._scheduled_user_response_event
        stop_event = self.session_stop_event
        if first_turn_event is None or user_response_event is None or stop_event is None:
            return

        await first_turn_event.wait()
        while (
            self.running
            and self.state == "active"
            and self.assistant_speaking
            and not user_response_event.is_set()
        ):
            await asyncio.sleep(0.05)

        if user_response_event.is_set():
            await stop_event.wait()
            return

        self._status(
            "scheduled session waiting for user response; "
            f"timeout={self.scheduled_response_timeout:.0f}s"
        )
        try:
            await asyncio.wait_for(
                user_response_event.wait(),
                timeout=self.scheduled_response_timeout,
            )
        except TimeoutError:
            self._status(
                "no user response to scheduled session; returning to idle",
                level="warning",
            )
            await self.control_queue.put(
                ("sleep", None, "scheduled-no-response")
            )

        await stop_event.wait()

    async def monitor_daily_practice_completion(self):
        stop_event = self.session_stop_event
        if stop_event is None:
            return

        while self.running and self.state == "active":
            if self._maybe_mark_daily_practice_complete():
                await stop_event.wait()
                return
            await asyncio.sleep(0.5)

    async def schedule_daily_session(self):
        now = dt.datetime.now().astimezone()
        next_run = next_scheduled_occurrence(now, self.daily_start_times)
        self._status(
            "daily session scheduled for "
            f"{next_run.isoformat(timespec='minutes')}; "
            f"session_mode={scheduled_session_mode(next_run.date())}"
        )

        while self.running:
            now = dt.datetime.now().astimezone()
            delay = (next_run - now).total_seconds()
            if delay > 0:
                await asyncio.sleep(min(delay, 30.0))
                continue

            scheduled_for = next_run
            next_run = next_scheduled_occurrence(
                scheduled_for
                + dt.timedelta(seconds=DAILY_START_CATCH_UP_SECONDS + 1),
                self.daily_start_times,
            )
            if self._daily_practice_completed_today(scheduled_for.date()):
                self._status(
                    "daily start time reached, but today's practice is already "
                    "complete; skipping automatic start"
                )
            elif self.state == "idle":
                session_mode = scheduled_session_mode(scheduled_for.date())
                self._status(
                    f"daily start time reached; starting session_mode={session_mode}"
                )
                await self.control_queue.put(
                    ("wake", session_mode, "daily-schedule")
                )
            else:
                self._status(
                    "daily start time reached while a session is already running; "
                    "skipping today's scheduled start",
                    level="warning",
                )

    async def send_text(self):
        while self.running:
            print("message > ", end="", flush=True)
            line = await asyncio.to_thread(self._read_stdin_line_blocking)
            if not line:
                self._status("stdin closed; stopping text input")
                return
            if isinstance(line, bytes):
                text = line.decode(errors="replace").rstrip("\r\n")
            else:
                text = str(line).rstrip("\r\n")
            normalized = normalize_phrase(text)
            if normalized == "q":
                self._status("quit requested from text input")
                await self.control_queue.put(("quit", None, "text"))
                return
            if self.state == "idle" and normalized == self.detector.wake_word:
                session_mode = "prompt" if self.no_auto_start_wake_word and not self.auto_start else "default"
                self._status(
                    f"wake word detected from text; session_mode={session_mode}"
                )
                await self.control_queue.put(("wake", session_mode, "text"))
                continue
            if self.state == "idle" and normalized == self.detector.mimic_wake_word:
                self._status("mimic wake word detected from text; session_mode=mimic")
                await self.control_queue.put(("wake", "mimic", "text"))
                continue
            if self.state == "idle" and normalized == self.detector.translate_wake_word:
                self._status("translate wake word detected from text; session_mode=translate")
                await self.control_queue.put(("wake", "translate", "text"))
                continue
            if (
                self.state == "idle"
                and not self.auto_start
                and normalized == self.detector.no_auto_start_wake_word
            ):
                self._status("no-auto-start wake word detected from text; session_mode=silent")
                await self.control_queue.put(("wake", "silent", "text"))
                continue
            if self.state in {"connecting", "active"} and normalized == self.detector.exit_word:
                self._status("exit word detected from text")
                await self.control_queue.put(("sleep", None, "text"))
                continue
            if self.session is not None and self.state == "active":
                while self.strict_turns and self.assistant_speaking:
                    await asyncio.sleep(0.05)
                self._mark_session_user_response("text")
                if (
                    self._scheduled_user_response_event is not None
                    and not self._scheduled_user_response_event.is_set()
                ):
                    self._scheduled_user_response_event.set()
                    self._status("text response detected for scheduled session")
                self._status("sending text turn to Gemini")
                await self._send_realtime_text_turn(text)
                self._status("text turn sent")

    def _is_recoverable_gemini_error(self, exc):
        message = normalize_phrase(str(exc))
        return any(pattern in message for pattern in RECOVERABLE_ERROR_PATTERNS)

    def _is_quota_or_billing_error(self, exc):
        message = normalize_phrase(str(exc))
        return any(pattern in message for pattern in QUOTA_OR_BILLING_ERROR_PATTERNS)

    def _is_unsupported_live_operation(self, exc):
        message = normalize_phrase(str(exc))
        return any(pattern in message for pattern in UNSUPPORTED_LIVE_OPERATION_PATTERNS)

    def _is_normal_session_close(self, exc):
        if isinstance(exc, asyncio.CancelledError):
            return True
        if isinstance(exc, errors.APIError) and getattr(exc, "code", None) == 1000:
            return True
        message = normalize_phrase(str(exc))
        return message in {"1000 none", "1000 ok"} or "connection closed ok" in message

    def _is_live_connect_retryable(self, exc):
        if self._is_quota_or_billing_error(exc) or self._is_unsupported_live_operation(exc):
            return False
        return isinstance(exc, (OSError, TimeoutError)) or self._is_recoverable_gemini_error(exc)

    async def _enter_live_session_with_retry(self, stack):
        for attempt in range(1, self.live_connect_attempts + 1):
            self._status(
                "connecting to Gemini Live; "
                f"attempt={attempt}/{self.live_connect_attempts}; "
                f"open_timeout={self.live_open_timeout:.0f}s; "
                f"proxy={'auto' if self.use_websocket_proxy else 'disabled'}; "
                f"ip_family={'IPv4' if self.live_force_ipv4 else 'auto'}"
            )
            try:
                connection = get_client(
                    live_open_timeout=self.live_open_timeout,
                    use_proxy=self.use_websocket_proxy,
                    force_ipv4=self.live_force_ipv4,
                ).aio.live.connect(
                    model=self.model,
                    config=self.live_config,
                )
                return await stack.enter_async_context(connection)
            except Exception as exc:
                if (
                    attempt >= self.live_connect_attempts
                    or not self._is_live_connect_retryable(exc)
                ):
                    raise
                self._status(
                    "Gemini Live connection failed; "
                    f"retrying in {self.live_connect_retry_seconds:.0f}s: {exc}",
                    level="warning",
                )
                await asyncio.sleep(self.live_connect_retry_seconds)

        raise RuntimeError("Gemini Live connection attempts exhausted")

    async def _send_realtime_text_turn(self, text):
        await self.session.send_realtime_input(activity_start=types.ActivityStart())
        await self.session.send_realtime_input(text=text or ".")
        await self.session.send_realtime_input(activity_end=types.ActivityEnd())

    async def _report_session_error(self, exc):
        message = str(exc).strip() or exc.__class__.__name__
        if self._is_quota_or_billing_error(exc):
            await self._announce(
                "Gemini quota or billing limit was reached. Returning to idle. "
                f"You can say {self.detector.wake_word} to retry later.",
                level="error",
            )
            self.logger.error("Gemini quota or billing error: %s", message)
            return
        if self._is_recoverable_gemini_error(exc):
            await self._announce(
                f"Gemini server error. Returning to idle. You can say {self.detector.wake_word} to reconnect.",
                level="error",
            )
            self.logger.error("recoverable Gemini error: %s", message)
            return
        if self._is_unsupported_live_operation(exc):
            await self._announce(
                "Gemini Live API rejected this model or session configuration. "
                f"Returning to idle. Details: {message}",
                level="error",
            )
            self.logger.error("unsupported Gemini Live operation: %s", message)
            return

        await self._announce(
            f"Session error. Returning to idle. Details: {message}",
            level="error",
        )
        self.logger.error("non-recoverable session error: %s", message)

    async def stop_session(self, reason):
        if self.state == "idle":
            self.logger.info("stop_session ignored in idle: reason=%s", reason)
            return

        self._status(f"stopping session; reason={reason}")
        self.logger.info("stop_session requested: reason=%s", reason)
        if self.state == "connecting" and self.session_task is not None:
            self.session_task.cancel()
        elif self.session_stop_event is not None:
            self.session_stop_event.set()

        if self.session_task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await self.session_task

    async def _cleanup_session(self, session_tasks):
        self._status("cleaning up session tasks")
        for task in session_tasks:
            task.cancel()
        for task in session_tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                if self._is_normal_session_close(exc):
                    self.logger.info("session task closed normally: %s", exc)
                else:
                    self.logger.exception("session task cleanup failure: %s", exc)

        self._maybe_mark_daily_practice_complete()

        self.assistant_speaking = False
        self.assistant_audio_streaming = False
        self._speaker_write_active = False
        self._model_audio_suppressed_until = 0.0
        self.user_activity_active = False
        self._user_activity_started_at = 0.0
        self._awaiting_model_response = False
        self._turn_end_sent_at = 0.0
        self._client_turn_audio.clear()
        if self.hybrid_turn_detector is not None:
            self.hybrid_turn_detector.reset()
        self.audio_in_queue = None
        self.out_queue = None
        self._clear_out_queue_pressure()
        self.session = None
        self.session_stop_event = None
        self._session_failure = None
        self.session_task = None
        self._scheduled_first_turn_complete_event = None
        self._scheduled_user_response_event = None
        self._session_mode = None
        self._session_active_started_at = 0.0
        self._session_user_responded = False
        self._set_state("idle")
        if self.running and not self.shutdown_requested:
            self._status(
                f"ready for wake word; say {self.detector.wake_word} to start a new session"
            )

    async def _run_session(self, session_mode, require_scheduled_response=False):
        self._session_mode = session_mode
        self._session_active_started_at = 0.0
        self._session_user_responded = False
        self._awaiting_model_response = False
        self._turn_end_sent_at = 0.0
        self._client_turn_audio.clear()
        if self.hybrid_turn_detector is not None:
            self.hybrid_turn_detector.reset()
        self._set_state("connecting")
        if require_scheduled_response:
            self._scheduled_first_turn_complete_event = asyncio.Event()
            self._scheduled_user_response_event = asyncio.Event()
        opening_prompt = self._build_opening_prompt(session_mode)
        self._status(
            "opening Gemini live session; "
            f"model={self.model}; "
            f"session_mode={session_mode}; "
            f"send_opening_prompt={opening_prompt is not None}; "
            f"search_enabled={self.enable_search}; "
            f"vad={'client-webrtc-explicit' if self.automatic_vad else 'local-rms-explicit'}; "
            f"open_timeout={self.live_open_timeout:.0f}s"
        )
        self.session_stop_event = asyncio.Event()
        self._session_failure = None
        session_tasks = []
        try:
            async with contextlib.AsyncExitStack() as session_stack:
                session = await self._enter_live_session_with_retry(session_stack)
                self.session = session
                self.audio_in_queue = asyncio.Queue()
                self.out_queue = asyncio.Queue(maxsize=5)
                self._clear_out_queue_pressure()
                self._set_state("active")
                self._session_active_started_at = self._loop_time()

                self._start_session_task(session_tasks, self.send_realtime(), "send_realtime")
                self._start_session_task(session_tasks, self.receive_audio(), "receive_audio")
                self._start_session_task(session_tasks, self.play_audio(), "play_audio")
                self._start_session_task(
                    session_tasks, self.monitor_session_health(), "monitor_session_health"
                )
                if session_mode in {"prompt", "mimic"}:
                    self._start_session_task(
                        session_tasks,
                        self.monitor_daily_practice_completion(),
                        "monitor_daily_practice_completion",
                    )
                if require_scheduled_response:
                    self._start_session_task(
                        session_tasks,
                        self.monitor_scheduled_response(),
                        "monitor_scheduled_response",
                    )

                if self.video_mode == "camera":
                    self._start_session_task(session_tasks, self.get_frames(), "get_frames")
                elif self.video_mode == "screen":
                    self._start_session_task(session_tasks, self.get_screen(), "get_screen")

                if opening_prompt is not None:
                    self._status(
                        f"sending opening prompt: {self.daily_prompt['title']} ({session_mode})"
                    )
                    await self._send_realtime_text_turn(opening_prompt)
                    self._status("opening prompt sent")
                else:
                    self._status("session started without opening prompt")

                await self.session_stop_event.wait()
                if self.state == "active":
                    self._set_state("closing")
                if self._session_failure is not None:
                    raise self._session_failure
        except asyncio.CancelledError:
            self.logger.info("session cancelled while state=%s", self.state)
            self._status("session cancelled")
            raise
        except Exception as exc:
            self.logger.exception("session failure")
            self._status(f"session failure: {exc}", level="error")
            if self.state in {"connecting", "active"}:
                self._set_state("closing")
            await self._report_session_error(exc)
        finally:
            await self._cleanup_session(session_tasks)

    async def start_session(self, reason, session_mode):
        if self.state != "idle":
            self.logger.info("start_session ignored in state=%s reason=%s", self.state, reason)
            return

        self._reload_daily_prompt()
        self.logger.info(
            "start_session requested: reason=%s session_mode=%s",
            reason,
            session_mode,
        )
        self._status(
            f"starting session; reason={reason}; session_mode={session_mode}"
        )
        self.session_task = asyncio.create_task(
            self._run_session(
                session_mode,
                require_scheduled_response=(reason == "daily-schedule"),
            )
        )

    def _prepare_application_restart(self):
        self.running = True
        self.state = "idle"
        self.control_queue = asyncio.Queue()
        self.audio_stream = None
        self.session = None
        self.audio_in_queue = None
        self.out_queue = None
        self.session_task = None
        self.session_stop_event = None
        self.input_task = None
        self.assistant_speaking = False
        self.assistant_audio_streaming = False
        self._speaker_write_active = False
        self._model_audio_suppressed_until = 0.0
        self.user_activity_active = False
        self._user_activity_started_at = 0.0
        self._last_user_voice_at = 0.0
        self._awaiting_model_response = False
        self._turn_end_sent_at = 0.0
        self._client_turn_audio.clear()
        if self.hybrid_turn_detector is not None:
            self.hybrid_turn_detector.reset()
        self._clear_out_queue_pressure()
        self._session_failure = None
        self._scheduled_first_turn_complete_event = None
        self._scheduled_user_response_event = None
        self._session_mode = None
        self._session_active_started_at = 0.0
        self._session_user_responded = False
        self.local_output_active = False
        self.detector.reset()

    async def _run_application(self):
        background_tasks = []
        try:
            self.logger.info("application start")
            self._status("application start")
            self._show_daily_prompt()
            if self.no_auto_start_wake_word and not self.auto_start:
                startup_message = (
                    f"Idle. Say {self.detector.wake_word} to start with today's prompt,"
                    f" say {self.detector.mimic_wake_word} for mimic mode,"
                    f" say {self.detector.translate_wake_word} for translate mode,"
                    f" or say {self.detector.no_auto_start_wake_word} to start without it."
                    f" Say {self.detector.exit_word} to return to idle."
                )
            else:
                startup_message = (
                    f"Idle. Say {self.detector.wake_word} to start,"
                    f" say {self.detector.mimic_wake_word} for mimic mode,"
                    f" say {self.detector.translate_wake_word} for translate mode,"
                    f" and say {self.detector.exit_word} to return to idle."
                )
            self._status(startup_message)

            self._start_background_task(background_tasks, self.listen_microphone(), "listen_microphone")
            if self.enable_text_input:
                self._start_background_task(background_tasks, self.send_text(), "send_text")
            if self.daily_start_times:
                self._start_background_task(
                    background_tasks,
                    self.schedule_daily_session(),
                    "schedule_daily_session",
                )

            if not self.wake_word_enabled:
                self._status("wake word disabled at startup; starting session immediately")
                await self.control_queue.put(("wake", "default", "startup"))

            while self.running:
                command, start_mode, reason = await self.control_queue.get()
                self._status(
                    f"received control command={command} session_mode={start_mode} reason={reason}"
                )
                if command == "wake":
                    if start_mode == "default":
                        session_mode = "prompt" if self.auto_start else "silent"
                    else:
                        session_mode = start_mode
                    await self.start_session(reason, session_mode=session_mode)
                elif command == "sleep":
                    await self.stop_session(reason)
                elif command == "quit":
                    self.shutdown_requested = True
                    self.running = False
                    await self.stop_session(reason)
                elif command == "restart":
                    self._status(
                        f"restarting application after background failure: {reason}",
                        level="warning",
                    )
                    return
                else:
                    self.logger.warning("unknown command=%s reason=%s", command, reason)
        except KeyboardInterrupt:
            self.shutdown_requested = True
            self.logger.info("keyboard interrupt")
            self._status("keyboard interrupt received")
        except Exception as exc:
            self.logger.exception("fatal application error")
            self._status(f"fatal application error: {exc}", level="error")
            await self._announce(f"Fatal error: {exc}", level="error")
            traceback.print_exception(exc)
        finally:
            self.running = False
            self._status("application shutdown start")
            try:
                await asyncio.wait_for(
                    self.stop_session("shutdown"),
                    timeout=APPLICATION_SHUTDOWN_TIMEOUT_SECONDS,
                )
            except TimeoutError:
                self._status(
                    "session shutdown timed out; forcing application recovery",
                    level="warning",
                )
                if self.session_task is not None:
                    self.session_task.cancel()
            for task in background_tasks:
                task.cancel()
            if background_tasks:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*background_tasks, return_exceptions=True),
                        timeout=BACKGROUND_SHUTDOWN_TIMEOUT_SECONDS,
                    )
                except TimeoutError:
                    self._status(
                        "background task shutdown timed out; continuing recovery",
                        level="warning",
                    )
            self._close_stdin_reader()
            await self._close_microphone_stream()
            self.logger.info("application stop")
            self._status("application stop")

    async def run(self):
        while not self.shutdown_requested:
            await self._run_application()
            if self.shutdown_requested:
                break

            self._status(
                "application loop stopped unexpectedly; restarting wake-word listener",
                level="warning",
            )
            self._prepare_application_restart()
            await asyncio.sleep(1.0)


if __name__ == "__main__":
    # A module-level reference keeps the fault-handler destination alive until
    # process exit, even when asyncio is interrupted or restarted.
    _crash_log = configure_crash_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        type=str,
        default=DEFAULT_MODE,
        help="pixels to stream from",
        choices=["camera", "screen", "none"],
    )
    parser.add_argument(
        "--no-auto-start",
        action="store_true",
        help="Disable auto start (model won't speak first).",
    )
    parser.add_argument(
        "--no-text",
        action="store_true",
        help="Disable console text input (run hands-free).",
    )
    parser.add_argument(
        "--list-mics",
        action="store_true",
        help="List available microphone input devices and exit.",
    )
    parser.add_argument(
        "--mic-index",
        type=int,
        default=None,
        help="PyAudio input device index (use --list-mics to find).",
    )
    parser.add_argument(
        "--strict-turns",
        action="store_true",
        help="Disable barge-in by not sending new input while the model is speaking.",
    )
    parser.add_argument(
        "--wake-word",
        type=str,
        default=DEFAULT_WAKE_WORD,
        help="Phrase that starts a Gemini session.",
    )
    parser.add_argument(
        "--mimic-wake-word",
        type=str,
        default=DEFAULT_MIMIC_WAKE_WORD,
        help="Phrase that starts mimic mode with a model answer and imitation feedback.",
    )
    parser.add_argument(
        "--translate-wake-word",
        type=str,
        default=DEFAULT_TRANSLATE_WAKE_WORD,
        help="Phrase that starts Japanese-to-English translation practice based on today's prompt.",
    )
    parser.add_argument(
        "--exit-word",
        type=str,
        default=DEFAULT_EXIT_WORD,
        help="Phrase that returns the app to idle.",
    )
    parser.add_argument(
        "--no-auto-start-wake-word",
        type=str,
        default=None,
        help="Alternate phrase that starts a Gemini session from idle when using --no-auto-start.",
    )
    parser.add_argument(
        "--no-wake-word",
        action="store_true",
        help="Start a session immediately, then fall back to wake-word mode after returning to idle.",
    )
    parser.add_argument(
        "--wake-min-confidence",
        type=float,
        default=WAKE_COMMAND_MIN_CONFIDENCE,
        help=(
            "Minimum Vosk word confidence required for wake phrases. "
            "Raise it to reduce false starts; lower it if wake words are missed."
        ),
    )
    parser.add_argument(
        "--wake-min-rms",
        type=float,
        default=WAKE_COMMAND_MIN_RMS,
        help=(
            "Minimum RMS floor counted as wake-phrase audio. "
            "The actual threshold also adapts to ambient idle noise."
        ),
    )
    parser.add_argument(
        "--wake-min-active-seconds",
        type=float,
        default=WAKE_COMMAND_MIN_ACTIVE_SECONDS,
        help=(
            "Minimum continuous active audio required for a wake phrase. "
            "Raise it to reject short impact sounds such as keyboard clicks."
        ),
    )
    parser.add_argument(
        "--daily-start-time",
        type=parse_clock_time,
        action="append",
        default=None,
        metavar="HH:MM",
        help=(
            "Add another local time for automatic daily practice. "
            "The default schedule runs every hour from 13:00 through 20:00."
        ),
    )
    parser.add_argument(
        "--no-daily-start",
        action="store_true",
        help="Disable the daily automatic conversation start.",
    )
    parser.add_argument(
        "--scheduled-response-timeout",
        type=float,
        default=DEFAULT_SCHEDULED_RESPONSE_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help=(
            "Return a scheduled session to idle if the user does not respond "
            "within this many seconds. Defaults to 60."
        ),
    )
    parser.add_argument(
        "--daily-practice-min-seconds",
        type=float,
        default=DEFAULT_DAILY_PRACTICE_MIN_SECONDS,
        metavar="SECONDS",
        help=(
            "Normal or mimic conversation duration that completes today's practice "
            "after a user response. Defaults to 60 seconds."
        ),
    )
    parser.add_argument(
        "--stt-model-path",
        type=str,
        default=os.environ.get("VOSK_MODEL_PATH", DEFAULT_STT_MODEL_PATH),
        help="Path to the local Vosk speech recognition model directory.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Gemini Live API model name. Defaults to GEMINI_LIVE_MODEL or the current Live preview.",
    )
    parser.add_argument(
        "--live-open-timeout",
        type=float,
        default=DEFAULT_LIVE_OPEN_TIMEOUT_SECONDS,
        metavar="SECONDS",
        help="WebSocket opening-handshake timeout. Defaults to 30 seconds.",
    )
    parser.add_argument(
        "--live-connect-attempts",
        type=int,
        default=DEFAULT_LIVE_CONNECT_ATTEMPTS,
        metavar="COUNT",
        help="Number of automatic Gemini Live connection attempts. Defaults to 3.",
    )
    parser.add_argument(
        "--live-connect-retry-seconds",
        type=float,
        default=DEFAULT_LIVE_CONNECT_RETRY_SECONDS,
        metavar="SECONDS",
        help="Delay between Gemini Live connection attempts. Defaults to 3 seconds.",
    )
    parser.add_argument(
        "--no-websocket-proxy",
        action="store_true",
        help="Bypass Windows/environment proxy settings for the Gemini Live WebSocket.",
    )
    parser.add_argument(
        "--live-ipv4",
        action="store_true",
        help="Force Gemini Live WebSocket connections to use IPv4.",
    )
    search_group = parser.add_mutually_exclusive_group()
    search_group.add_argument(
        "--search",
        action="store_true",
        help="Enable Google Search grounding for Live sessions.",
    )
    search_group.add_argument(
        "--no-search",
        action="store_true",
        help="Explicitly disable Google Search grounding for Live sessions.",
    )
    vad_mode_group = parser.add_mutually_exclusive_group()
    vad_mode_group.add_argument(
        "--auto-vad",
        dest="automatic_vad",
        action="store_true",
        default=True,
        help=(
            "Automatically detect speech locally with WebRTC VAD and send "
            "explicit turn boundaries (default)."
        ),
    )
    vad_mode_group.add_argument(
        "--manual-vad",
        dest="automatic_vad",
        action="store_false",
        help="Use fixed local RMS thresholds and explicit turn boundaries.",
    )
    parser.add_argument(
        "--vad-start-rms",
        type=float,
        default=USER_SPEECH_START_RMS,
        help="RMS level that starts local speech tracking/manual VAD.",
    )
    parser.add_argument(
        "--vad-end-rms",
        type=float,
        default=USER_SPEECH_END_RMS,
        help="RMS level below which local speech tracking/manual VAD can end.",
    )
    parser.add_argument(
        "--vad-silence-seconds",
        type=float,
        default=USER_SPEECH_SILENCE_SECONDS,
        help="Seconds of low RMS before ending a user speech activity.",
    )

    args = parser.parse_args()

    if not 0.0 <= args.wake_min_confidence <= 1.0:
        parser.error("--wake-min-confidence must be between 0.0 and 1.0.")
    if args.wake_min_rms < 0.0:
        parser.error("--wake-min-rms must be non-negative.")
    if args.wake_min_active_seconds < 0.0:
        parser.error("--wake-min-active-seconds must be non-negative.")
    if args.scheduled_response_timeout <= 0.0:
        parser.error("--scheduled-response-timeout must be positive.")
    if args.daily_practice_min_seconds <= 0.0:
        parser.error("--daily-practice-min-seconds must be positive.")
    if args.live_open_timeout <= 0.0:
        parser.error("--live-open-timeout must be positive.")
    if args.live_connect_attempts < 1:
        parser.error("--live-connect-attempts must be at least 1.")
    if args.live_connect_retry_seconds < 0.0:
        parser.error("--live-connect-retry-seconds must be non-negative.")

    if args.list_mics:
        list_input_devices()
        raise SystemExit(0)

    enable_search = None
    if args.search:
        enable_search = True
    elif args.no_search:
        enable_search = False

    main = AudioLoop(
        video_mode=args.mode,
        auto_start=(not args.no_auto_start),
        enable_text_input=(not args.no_text),
        mic_index=args.mic_index,
        strict_turns=args.strict_turns,
        wake_word=args.wake_word,
        mimic_wake_word=args.mimic_wake_word,
        translate_wake_word=args.translate_wake_word,
        exit_word=args.exit_word,
        no_auto_start_wake_word=args.no_auto_start_wake_word,
        wake_word_enabled=(not args.no_wake_word),
        stt_model_path=args.stt_model_path,
        model=args.model,
        enable_search=enable_search,
        vad_start_rms=args.vad_start_rms,
        vad_end_rms=args.vad_end_rms,
        vad_silence_seconds=args.vad_silence_seconds,
        automatic_vad=args.automatic_vad,
        wake_min_confidence=args.wake_min_confidence,
        wake_min_rms=args.wake_min_rms,
        wake_min_active_seconds=args.wake_min_active_seconds,
        daily_start_times=(
            ()
            if args.no_daily_start
            else tuple(
                sorted(
                    set(DEFAULT_DAILY_START_TIMES)
                    | set(args.daily_start_time or ())
                )
            )
        ),
        scheduled_response_timeout=args.scheduled_response_timeout,
        daily_practice_min_seconds=args.daily_practice_min_seconds,
        live_open_timeout=args.live_open_timeout,
        live_connect_attempts=args.live_connect_attempts,
        live_connect_retry_seconds=args.live_connect_retry_seconds,
        use_websocket_proxy=(not args.no_websocket_proxy),
        live_force_ipv4=args.live_ipv4,
    )
    try:
        asyncio.run(main.run())
    except KeyboardInterrupt:
        pass
