### install

for raspberry pi users:
```text
[Unit]
Description=My Python Script (uv venv)
After=network.target

[Service]
User=t-hara
WorkingDirectory=/home/t-hara/speak
ExecStart=/bin/bash -lc '/home/@@@@_user_name_@@@@/.local/bin/uv run python speak.py --wake-word "gemini" --exit-word "see you" --stt-model-path "/home/@@@@_user_name_@@@@/speak/vosk-model-small-en-us-0.15" --mic-index @@@@_yourmic_index_@@@@ --strict-turns --mode none'
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target

```

```bash
sudo apt update
sudo apt install portaudio19-dev
sudo systemctl daemon-reload
sudo systemctl enable myscript.service
sudo systemctl start myscript.service
```

common setup:

```bash
uv sync
export $GEMINI_API_KEY="your_gemini_api_key"
wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
unzip ./vosk-model-small-en-us-0.15.zip
uv pip install vosk
```

### examples
```bash
uv run python speak.py
uv run python speak.py --list-mics
uv run python speak.py --wake-word "gemini" --exit-word "see you" --stt-model-path "./vosk-model-small-en-us-0.15" --mic-index 4 --strict-turns --mode none
uv run python speak.py --wake-min-confidence 0.85 --wake-min-active-seconds 0.30 --wake-word "hello" --exit-word "see you" --stt-model-path "./vosk-model-small-en-us-0.15" --mic-index 4 --strict-turns --mode none
uv run python speak.py --wake-word "gemini" --mimic-wake-word "copy mode" --exit-word "see you" --stt-model-path "./vosk-model-small-en-us-0.15" --mic-index 4 --strict-turns --mode none
uv run python speak.py --no-auto-start --no-auto-start-wake-word "start talking" --wake-word "gemini" --exit-word "see you" --stt-model-path "./vosk-model-small-en-us-0.15" --mic-index 4 --strict-turns --mode none
```

### Windows launcher with automatic recovery

On Windows, double-click `start_speak.cmd` instead of keeping a manually typed
PowerShell command open. It starts Speak with the recommended hands-free
settings, keeps the console window open, and restarts the Python process after
an unexpected non-zero exit. Normal `q`/Ctrl+C shutdowns are not restarted.
Launcher exits are recorded in `logs/launcher.log`.
The Windows launcher uses `gemini` to start today's prompt and `start talking`
to connect without an opening prompt. The previous `hello` idle trigger has
been removed to reduce false starts; `hello` still ends an active session.
Native crash diagnostics (when Python can capture the fault) are appended to
`logs/native-crash.log`. If the console suddenly returns to the command prompt
without an `application stop` message, keep both logs and the daily log in
`logs/` for diagnosis. Use `start_speak.cmd` to enable automatic recovery;
running `uv run python speak.py ...` directly does not provide process-level
restarts. The launcher also enables unbuffered output and early fault reporting.

The launcher uses the Windows default input device instead of a fixed microphone
index. To override it from PowerShell, pass additional arguments:

```powershell
.\start_speak.ps1 -MicIndex 1
```

### hourly afternoon conversations

While the app is running, it automatically starts daily practice every hour
at `13:00`, `14:00`, `15:00`, `16:00`, `17:00`, `18:00`, `19:00`, and `20:00`
in the computer's local time. The practice mode alternates by calendar day:

- November 10, 2026: mimic mode (`mimic`), where Gemini gives a model answer
  first and the user imitates it, with feedback and retries.
- November 11, 2026: normal conversation (`prompt`), where the user answers
  Gemini's questions in their own words.
- November 12 onward: repeat the two-day cycle.

The date determines the mode, so all starts on the same day use the same mode,
including after a restart. Missing a day does not shift the calendar cycle.
Manual wake phrases continue to select their corresponding modes. After Gemini
finishes its first message, the app waits up to 60 seconds for sustained
microphone activity. If nobody responds, it returns to idle wake-word mode
automatically.

Once a normal or mimic session has a real user response and remains active for at
least 60 seconds, practice is complete for that date and all remaining
automatic starts are skipped. The completion date is saved in
`state/daily_practice_date.txt`, so an application restart does not reset it.

```bash
uv run python speak.py \
  --scheduled-response-timeout 60 \
  --daily-practice-min-seconds 60 \
  --mode none
```

Use `--no-daily-start` to disable the schedule. `--daily-start-time HH:MM` adds
an extra time to the default schedule. A legacy `--daily-start-time 20:00` in
an existing startup command is harmless because 20:00 is already included. If
another conversation is active at a scheduled time, that start is skipped. The
app must stay running (for example, as the systemd service above) for the
schedule to fire.

### Gemini Live connection timeouts

Gemini Live WebSocket connections wait up to 30 seconds and retry up to three
times by default. If regular HTTPS works but Windows repeatedly reports
`timed out during opening handshake`, try bypassing a stale system proxy:

```bat
uv run python speak.py --no-websocket-proxy --mode none
```

If `Test-NetConnection` reports failed connections to addresses beginning with
`2001:`, the machine has a broken IPv6 route. Force the Live WebSocket to IPv4:

```bat
uv run python speak.py --no-websocket-proxy --live-ipv4 --mode none
```

The timeout and retry behavior can also be adjusted with
`--live-open-timeout`, `--live-connect-attempts`, and
`--live-connect-retry-seconds`.

`--wake-min-confidence` controls how confident Vosk must be before an idle wake
phrase is accepted. The default is `0.80`; try `0.85` or higher if the app
starts without you saying the wake word. Say the configured phrase on its own:
only a final recognition result matching the whole phrase is accepted.
Wake phrases also require `0.25` seconds of continuous audio above an adaptive
RMS threshold. After an initial 0.5 seconds of calibration, the threshold is the
higher of `--wake-min-rms 45` and 2.5 times the lower fifth of recent idle RMS
samples (about 3 seconds). This prevents steady background noise above 45 from
counting as sustained wake speech. Short impact sounds are also filtered by
the duration requirement; use `--wake-min-active-seconds 0.30` for stricter
filtering. Lowering `--wake-min-rms` cannot override the ambient-noise threshold.
Accepted detections, their recognized text, and the threshold are recorded in
the daily log under `logs/`. These filters reduce false starts but cannot
guarantee that speech recognition never mistakes a sound for a wake phrase.

By default the app uses `models/gemini-2.5-flash-native-audio-preview-12-2025`,
because this project uses Google Search grounding in no-auto-start sessions.
To try another Live API model without editing the script, pass `--model ...` or
set `GEMINI_LIVE_MODEL`.

### daily prompts
Auto-start scenarios are loaded from `./prompts/*.md`.
The app picks one markdown file per day based on the current date, so the same day always uses the same scenario.
At startup, the selected scenario is shown in the console as `[prompt] ...`.
The prompt list is also reloaded whenever a session starts, so edits under `./prompts` are picked up without restarting the app.

Current starter set:
- conference discussion / Q&A
- conference small talk
- administrative tasks
- daily life / settling in

To add a new scenario, drop another markdown file into `./prompts`.
The full markdown content is sent as the opening prompt when auto-start is enabled.

English correction is also part of the shared system instructions, including
free conversation started without an opening prompt. After an English reply,
Gemini is instructed to correct one or two clear grammar or phrasing problems
before continuing: say the corrected English sentence aloud, give a short
Japanese explanation, then respond to the content in English. Natural, correct
answers do not need forced corrections. Shadowing and translation modes keep
their existing retry rules. This is model-directed behavior; actual correction
quality still needs to be checked in a live conversation.

### sample for `--no-auto-start`
When you start with `--no-auto-start`, Gemini connects without sending the first turn.
In this mode, the Live session also enables the Google Search tool. Pass
`--no-search` only when you want a plain voice session.
By default, local WebRTC VAD detects both speech start and speech end. The app
buffers each utterance and sends explicit `activity_start`, audio, and
`activity_end` messages, so conversation does not depend on Gemini's
server-side detector retaining the correct state. Short noises such as keyboard
clicks are filtered without microphone-specific RMS tuning. The startup log
shows `vad=client-webrtc-explicit` when this mode is active.

With `--strict-turns`, conversation audio is not sent to Gemini until local
playback finishes, followed by a 0.6-second echo grace period. Speak your
conversation reply after that pause so speaker output is not mistaken for it.
The exit word (`hello` in the Windows launcher) is still recognized locally
during playback: say it on its own, then pause briefly for recognition to finish.
During playback/echo, only a confident final result containing the exit phrase
alone (or repeated) is accepted. Ordinary listening also accepts partial exit
results for a quicker response. The exit command itself is not sent to Gemini.
Exit recognition uses a separate decoder limited to the configured exit phrase
and an unknown-word alternative, using Vosk's
[grammar recognition API](https://github.com/alphacep/vosk-api/blob/master/python/example/test_words.py).
The unrestricted wake decoder is only used outside active/connecting sessions.
When playback and its echo grace period end, the exit decoder is recreated so old
model speech cannot hold the next command in a final-result wait.
Local WebRTC speech detection finalizes short exit utterances after roughly
0.3 seconds of detected non-speech instead of waiting for Vosk's longer endpoint.
This does not distinguish a user's voice from a speaker echo. Console lines
starting with `exit recognition` show recognized text, partial/final status,
playback state, and whether the command was accepted. If an exit is missed,
keep those lines to distinguish recognition failures from rejected commands.
Speaker audio containing only the exit phrase can still cause a false exit;
this local recognition filter is not acoustic echo cancellation.
Gemini is instructed to ask at most one question per turn and wait for your reply.

For troubleshooting, `--manual-vad` switches back to local RMS-based activity
signals. In that mode, `--vad-start-rms`, `--vad-end-rms`, and
`--vad-silence-seconds` control the thresholds.
If you also set `--no-auto-start-wake-word`, you get two idle startup paths:
- `--wake-word`: start with today's prompt
- `--mimic-wake-word`: start mimic mode with a model answer first
- `--translate-wake-word`: start Japanese-to-English translation practice
- `--no-auto-start-wake-word`: start without today's prompt

### mimic mode
`--mimic-wake-word` starts a shadowing-style session based on today's daily prompt.
In this mode, Gemini should:
- give a polished model answer first
- wait for the user to imitate it
- check how closely the user copied the wording and meaning
- give feedback on pronunciation, rhythm, stress, and missing or changed words
- ask for a retry

Default mimic wake word: `copy mode`

### translate mode
`--translate-wake-word` starts an instant sentence translation session based on today's daily prompt.
In this mode, Gemini should:
- prepare a polished model answer internally
- say the numbered Japanese translation of that answer first
- ask the user to express it in English
- give feedback in Japanese about meaning and naturalness
- keep the user on the same sentence until it becomes natural enough, then move on
- continue for at least 10 completed numbered practice items before wrapping up
- finish with a numbered quick review test where Gemini says each practiced Japanese prompt and the user translates it into English

Default translate wake word: `translate`

````md
# hands-free no-auto-start sample

- idle wake word: `gemini`
- mimic wake word: `copy mode`
- translate wake word: `translate`
- no-auto-start idle wake word: `start talking`
- exit word: `see you`

example:

```bash
uv run python speak.py \
  --no-auto-start \
  --wake-word "gemini" \
  --mimic-wake-word "copy mode" \
  --translate-wake-word "translate" \
  --no-auto-start-wake-word "start talking" \
  --exit-word "see you" \
  --stt-model-path "./vosk-model-small-en-us-0.15" \
  --mic-index 4 \
  --strict-turns \
  --mode none
```
````
