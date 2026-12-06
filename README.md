# AI business card

A phone number that works as an interactive audio portfolio. A caller is greeted by an AI
voice agent, routed between specialist agents that run on different voice providers, and
can be transferred to a human.

Stack: Telnyx (phone), Pipecat (audio), LangGraph + LangChain (routing, state, tools).

## Status

M1 to M5 are done: the agents run as a text chat and on a phone call.
On the phone, each agent has its own voice. Three agents run on Google Gemini Live (the greeting agent
is one of them) and three on OpenAI Realtime; a handoff changes the voice and the provider in under a second. The tools (save a lead,
call stats, transfer to the owner) run from the voice model's requests. The line recognises a
returning caller by the name they give, looks up a new caller's carrier and area, and limits calls, call length, and
transfer hours. When a voice provider stops answering, the call moves to another provider.

The tour agent can tell the caller how fast the agents answered and what the call has cost so far.
A small model on the server hears how the caller sounds; see "The server hears how the caller sounds (Pipecat Voice Reader)".
With LangSmith set up, every call is traced; see "Tracing with LangSmith (M6)".
After hangup a grader scores each call against eleven rules, and the figures and the scores are stored for a public report;
see "A grader scores each call after hangup" and "Call analytics and the public report".
A failed rule starts a job on GitHub that opens a pull request with a fix, with no action from the owner.
When the first try falls short, the coding agent gets one second try;
see "The improvement loop: a failed rule opens a pull request".
With the owner's CRM connected, each call that left a message is written to it after hangup;
see "The owner's CRM over MCP (off by default)".

Dropped: the local pipeline leg (M7). Its timing spike showed it would answer about 1 s slower; see "Pipeline leg spike (M7)".

| Agent | Job |
|---|---|
| `classifier` | Greets, asks why the caller called, routes |
| `profile` | Answers questions about the owner from `profile.md` |
| `tour` | Explains how this system works, with live facts from the call |
| `consultant` | Asks about the caller's business and suggests uses |
| `contact` | Connects the caller to the owner, or takes a message: a name and one line on what they want |
| `feedback` | Takes a bug report or a feature idea about the line itself, for a GitHub issue after the call |

## Run

```sh
uv sync
cp .env.example .env        # set LLM_MODEL, the matching API key, OWNER_NAME, OWNER_PHONE
$EDITOR profile.md          # replace the placeholder facts with yours
uv run chat                 # text conversation with the agents
uv run pytest               # routing and tool tests; no API key needed
```

`LLM_MODEL` takes `<provider>:<model>`, for example `anthropic:claude-opus-5-5`,
`openai:gpt-5.5`, or `google_genai:gemini-3.8-pro`.

## Telnyx setup (for the phone milestones)

```sh
bash scripts/telnyx-setup.sh
```

The wizard opens each Telnyx portal page, says what to copy, and writes `TELNYX_API_KEY`,
`TELNYX_PUBLIC_KEY`, `TELNYX_PHONE_NUMBER`, and `TELNYX_APP_ID` into `.env`. It creates the
Voice API application and connects the number by API. Re-running keeps saved values.

## Run the phone server (M2)

```sh
sudo tailscale up                 # once per boot
tailscale funnel --bg 8000        # once; publishes https://<node>.<tailnet>.ts.net -> localhost:8000
uv run serve                      # FastAPI on 127.0.0.1:8000
```

At startup the server sets the Telnyx Voice API application's webhook URL to `PUBLIC_URL/webhooks/telnyx`.
This check, and the check for an outbound voice profile, run in the background: the server takes calls
about 0.3 s after its imports end, and the first call waits for the checks only if they are still running.
Telnyx sends call events there; the server answers each call with bidirectional PCMU media streaming
to `wss://.../media/<token>`, where Pipecat bridges the audio to the active agent's voice leg.

The token protects the media endpoint. A webhook carries Telnyx's signature, but a media stream carries
none. So the server puts a random one-time token in each stream URL that it gives Telnyx, and the media
endpoint refuses a stream with no valid token (`telephony/stream_tokens.py`). Without this, anyone could
open a paid AI session with no phone call, outside the guardrails.

### How a voice call runs (M4)

Every agent gets its own OpenAI Realtime session, opened when the call starts, behind Pipecat's
`LLMSwitcher`. OpenAI fixes a session's voice once it has spoken, so a voice change needs a new
session; pre-opening them turns a 3-4 s reconnect gap into a switch under 1 s. A handoff tool call
settles in the shared context, the switcher activates the target agent's session, and that session
replays the context and answers. The session the caller left is reset in the background, so a
handoff back to it is clean.

### Handoff rules in voice mode

- **The agent that gets the call answers the caller.** A handoff is refused while the caller has not spoken to the new agent. Without this rule, two agents passed one caller back and forth.
- **An agent cannot hand the call to itself.**
- **The caller's audio is silence until the greeting starts.** A click on the line at the start of a call was answered with a second greeting.
- **A session gets only the tool results of its own tool calls.** When the call returns to an OpenAI agent, the results that other agents wrote are marked as known, and the audio item of its old session is forgotten. OpenAI rejects both, and the session then restarts.
- **A tool result goes to Amazon Nova as a JSON object.** Bedrock rejects a plain sentence.
- **The next agent reads the caller's last words.** Pipecat can commit a caller's turn more than 1.5 s after a Nova agent calls a handoff tool. The handoff waits 0.5 s, then adds the words to the shared context itself.
- **The next agent reads the call so far.** All agents share one conversation, and a handoff replays it. An OpenAI Realtime session gets it from Pipecat as one JSON text, called "a previously saved conversation", and a small model uses that badly: the contact agent asked for a project that the caller had described to the consultant agent. So the handoff message repeats the last 16 turns word for word (`call_so_far`).
- **The next agent reads the caller's name.** When the caller gave or confirmed a name, the handoff message says it, and says never to ask for it again.

### Noise on the line

OpenAI's voice detection decides when a caller's turn starts, and a start cuts the agent off. No detection mode tells a cough from a word: server detection at `OPENAI_VAD_THRESHOLD=0.8`, semantic detection (`OPENAI_TURN_DETECTION=semantic`) and a local Silero model all took recorded coughs for speech. Semantic detection also answered slower on real calls (a median of 1.4 s against 0.7 s). The default is server detection at 0.8.

So the server handles the recovery (`voice/cutoff.py`):

- When a caller's sound starts, the server puts a note into the active agent's session. The note says what to do if the turn has no clear words.
- A sound that cut the agent off: the agent says the cut sentence again and goes on. A "yes", "okay", "right" or "mm-hm" in the middle of the agent's sentence counts as such a sound: it says that the caller listens. Read as an answer, it leaves the sentence unfinished: a likely cause of a caller's report of an agent that stops in the middle of a sentence.
- A sound in silence: the agent says "I didn't catch that. Could you say it again?" It does not ask its last question again: a greeting agent asked it after each "um", and a feedback agent asked "anything else?" again after the caller said no.
- A turn with clear words: the agent forgets the note and answers the words. A short "yes" or "no" is clear words.
- A note lives for one answer. The server deletes it when the agent next starts to speak.

Limits: the notes work for agents on OpenAI Realtime only; Gemini Live and Nova Sonic do not report the start of a caller's turn, and Phonic cannot take a note out again (see "A fourth provider: Phonic"). The greeting agent runs on Gemini Live by default, so it gets no notes; with `AGENT_LEGS=classifier=openai_realtime` it gets them. The results come from simulated calls with recorded coughs, not from a tuned production system.

`SAVE_CALLER_AUDIO=true` writes the caller's side of each call to `data/caller_audio/` as a WAV file, so you can hear what the detector heard. It holds callers' voices: it is off by default and the folder is git-ignored.

### A tool name said aloud

A speech-to-speech model sometimes speaks a tool call as text. On a real call a Nova Sonic agent said "call transfer to underscore underscore contact", made no tool call, and went silent. The server reads each agent's text (`voice/spoken_tool.py`). If an agent says the name of a handoff tool and no tool call follows in 0.4 s, the server makes the handoff itself.

### The same words two times in one answer

An OpenAI Realtime answer can hold more than one audio item, and sometimes the second item is a copy of the first. On a real call the caller heard the full greeting two times, 18 seconds in all. The audio of an answer arrives much faster than it plays, so the server holds each later item until its first 24 letters are known (`voice/repeat.py`). A copy is dropped; an item with new words plays in order. An item that gets no text within about 3 seconds of audio plays, so the guard can never make an agent silent.

### The greeting

The first words of a call are exact (`greeting_words` in `agents/specs.py`); the first message of the call gives them to the greeting agent word for word.

- `OWNER_NAME_PRONUNCIATION` tells every agent how to say the owner's name, in plain words. It is a hint in the prompt: the voice models take no phonetic markup.
- `RESPELLINGS` is the stronger tool when a voice still says a name wrong. It holds `<written>=<respelling>` pairs, for example `Lovelace=Luv-layss`. A voice model says a word the way the word is written in the text it reads. So the server puts the respelling in everything a voice model reads: the instructions, the greeting, each tool result. The lead email, the call summary, the log and the text chat keep the written word (`voice/respell.py`).
- Every caller hears the same first words. With `BRAND_NAME` set: "Hi, you've reached <brand>. I'm one of six
  AI agents <owner> built, and this call is a live sample of the work <first name> does for clients. This call is
  recorded and reviewed by AI to improve the line. I remember callers, so first: who am I speaking with?" Without a brand, the first sentence is "Hi, you've reached
  <owner>'s AI business card." The words say nothing about an earlier call, so they leak nothing.
- The caller gives a name. The classifier says "Thanks, <name>." and calls `identify_caller`. Code checks the
  name (see "Caller memory" below), and the tool result gives the next words exactly.
- A new caller, or a name with no match: "Nice to meet you, <name>. <first name> is a software engineer and
  architect, available for contract work or a full-time role. <first name>'s work covers new platforms and APIs,
  cloud systems, modernizing old code, and AI agents like the ones on this call. Right now you're talking to a
  graph of AI agents on models from <n> companies, with caller memory and RAG search over <first name>'s writing.
  Interrupt me any time. Try asking me <tip>. So, do you have a project or a role in mind, or would you like
  to look around first?" The company count comes from the legs that the call runs on (`companies_phrase`).
- A name that matches an earlier caller on the number: "Welcome back, <name>. Last time you asked about <topic>.
  Want to pick up there, or start something new?" Without a stored topic: "Welcome back, <name>. Good to hear
  from you again. What can I do for you today?"
- The tip is picked at random per call, and each one starts a real feature: "what this call has cost so far",
  "which AI model you're talking to right now", and "to forget you". With the RAG search on, also
  "what <first name> thinks about microservices" and "... about technical debt". Edit `CALL_TIPS` and `WRITING_TIPS`.
- The consultant agent covers software engineering in general (products, platforms, APIs, cloud, architecture,
  modernizing old systems) as well as AI, and it says so when plain software is the better tool.

### The greeting from a recording

A new call can open with a stored recording of the greeting in place of the model's voice (`voice/stored_greeting.py`). The first word then comes at once, and the owner's name sounds the same on every call. Asked to say the greeting, Gemini Live said the surname wrong in about 6% of answers, and the caller waited a median of about 0.65 s for the first audio.

- Make it with the settings of the server that plays it: `uv run record-greeting takes/` saves three takes (one short Gemini Live session each, well under one cent; `--takes N` for more), each with Gemini's transcript. Listen, then `uv run record-greeting --install takes/take-2.wav`. The install trims the silence at both ends and writes `voice/greeting.wav` (24 kHz mono) and `voice/greeting.json`. Commit both; the next deploy carries them.
- The sidecar holds a sha256 of the spoken greeting words (respellings included), the leg, the voice and the Gemini model, not the values. A call plays the recording only when all four still match, when `STORED_GREETING` is on (the default), and when the call is new: after a transfer attempt or a provider failure the model speaks as today. In any other case the log says why, in one line, and the model says the greeting.
- The recording goes down the pipeline as an answer from the greeting agent: the leveler, the output transport, the transcript, the trace and the call figures see it as that (no tokens). The agent's Gemini session gets the greeting as its own words, with no order to answer, so the agent answers the caller's first words. Caller audio stays silent for the first 0.4 s, for a click of the line; after that, the caller's first transcribed words stop the recording. The 8 s watchdog stays: no audio means a failed greeting and a provider change.

### Live transfer to the owner

A transfer is an outbound call from the Telnyx application to `OWNER_PHONE`. Telnyx refuses it
(error 10010) until the application has an outbound voice profile. Run this once:

```bash
uv run setup-transfer
```

It creates a profile named `ai-business-card` (US destinations only, 2 calls at a time, 5 USD per day)
and assigns it to the application. Without a profile the server logs `LIVE TRANSFER IS OFF` at start,
and the contact agent takes a message and offers no transfer.

A message is the normal case, and a transfer needs the caller's own words. "Leave a message with
the owner", "email the owner", and "have the owner call me" are messages: the contact agent takes the
message with `save_lead`, and a saved message never leads to a transfer. Before a transfer, the server
reads the caller's last four turns in the transcript. If none of them asks to speak, talk, or be
connected (`LIVE_REQUEST` in `graph/tools.py`), no transfer is made and nothing is saved. The agent then
asks one question: a message, or a live connection. The answer decides. This word list is the fallback.
With a Jev key, a decision model reads the caller's words for their meaning: see the next section.

### A decision model reads the caller's request (Jev)

`LIVE_REQUEST` is a word list, and a word list reads words, not meaning. It fails in two directions:

- "Is he around? I'd love a quick word with him" asks for a live call, and holds none of the words.
- "Have him call me back. I can't talk right now" asks for a message, and holds the word "talk".

With `TYPESAFE_API_KEY` set, Jev decides, and the word list is only the fallback. Jev is the decision model
of TypeSafe AI (`decisions.py`). It writes no text. It answers one typed yes or no question with the
probability of a yes.

1. The server sends Jev the end of the call, from the caller's fourth-last turn on, and one question:
   "Did the caller ask, in their own words, to speak with the owner on this call?"
   The request also says whose business card this is, so Jev knows who "him" is.
2. The probability decides (`LIVE_CALL_YES` and `LIVE_CALL_NO` in `graph/tools.py`):

| Probability | What happens |
|---|---|
| 0.8 or more | The transfer goes ahead. |
| Above 0.3, under 0.8 | No transfer. The agent asks one question: a message, or a live connection. |
| 0.3 or less | No transfer. The agent takes a message. |

3. With no decision, the word list decides, as it does without a key.

- Jev can never stop a call. After `JEV_TIMEOUT_MS` (500), or on any error, there is no decision. The request
  has no retry.
- The yes limit is 0.8, above the 0.7 that TypeSafe gives as a start, because a wrong yes rings the owner's phone.
- A wrong no costs one question: the agent asks, and the caller's answer lets the transfer go ahead.
- The time: every first transfer request waits for Jev's answer, at most `JEV_TIMEOUT_MS`. When the word
  list has no match, the handler already waits 0.8 s for the transcript of the caller's last turn, and the
  server opens the connection to Jev during that wait.
- A caller who only says yes to the agent's offer has not asked in their own words. The question says so.
- A caller who asked to be forgotten is not sent to Jev. The word list decides for that caller.
- The log line is `Jev read the transfer request: 0.93 in 212 ms (jev-1.14.0; word list: miss): the transfer goes ahead`.
  It names the word list's answer too, so the log shows each case where the two differ.
  `get_call_stats` gives the tour agent the probability and the time, so it can say them on the call.
- `uv run check-jev` sends 16 made-up samples and prints each probability and time. Run it after you
  set the key, and after each change to the question.
- Measured on 2026-11-19 with `jev-latest`, 16 samples: each request for a live call got 0.96 or more, and
  each other line got 0.09 or less. No sample came near a limit. A request took 71 to 165 ms on an open
  connection. The first request opens the connection, and took 141 to 377 ms in four runs.
- Context decides the result. With no line that names the owner, "Can I speak to him?" got 0.74, under the
  yes limit. With that line it got 0.97. So `conversation_state` always sends it.
- Not measured: a real call. The samples are short and clean, and a real transcript is not.

How a transfer runs (`telephony/transfers.py`):

1. A caller who asks to speak to the owner gives only a name. `request_owner_transfer` saves the name and the
   reason as a lead, so a call that is not answered still leaves a record.
   This happens only when the owner's phone will ring. A transfer that is refused (outside
   `TRANSFER_HOURS`, or not possible on this server) sends no email at that moment: the agent offers
   to take a message, and that message is the one email. If the caller hangs up without a message,
   the "asked to speak to you" email goes out when the call ends. A message that the caller leaves
   after a transfer nobody answered is a new record with its own email.
2. A gate waits for the agent's goodbye line to finish. Then the media stream stops and the transfer
   starts. Telnyx refuses a transfer while streaming is on (error 90045).
3. The owner's phone rings for `TRANSFER_RING_SECS` (25). If the owner picks up, the two are connected.
4. If the owner does not pick up, or Telnyx refuses the transfer, the media stream starts again. The
   contact agent comes back with the whole conversation and says the owner will call back.
5. Telnyx's built-in voice speaks only when the stream cannot start again.

### Call screening: the owner accepts with a key

`TRANSFER_SCREENING=true` is the default. The server then does not use the Telnyx transfer command.

1. The agent says "I am calling Brad now. Please hold." The server stops the media stream.
2. The server plays a ring tone to the caller, in a loop. It calls the owner's phone as a separate call.
3. The owner answers. A Telnyx voice says: "Voice card call from Dana Reyes. <the reason>. Press 1 to accept.
   Press 2 to decline." The caller still hears the ring tone.
4. On key 1, the server stops the ring tone and connects the two calls.
5. On key 2, or no key, the server hangs up the owner's call. The contact agent comes back to the caller.

The caller never hears the owner's phone, so the caller never hears a voicemail greeting. A voicemail cannot
press 1. The question is asked twice, and each time the owner has `TRANSFER_ACCEPT_SECS` (6) seconds for a key.
With `TRANSFER_VOICEMAIL_DETECTION=true`, a detected machine ends the wait a few seconds after the answer.

- The ring tone is made in code (`telephony/hold_audio.py`) and served at `/audio/ringback.wav`.
- `TRANSFER_HOLD_AUDIO_URL` replaces it with any WAV or MP3 file, for example hold music you have a licence for.
- Screening needs `TELNYX_APP_ID` and `PUBLIC_URL`. Without the app id, the server uses the plain transfer below.

### When the owner's voicemail answers (without call screening)

A voicemail answers a transfer like a person does. Without a check, the caller lands in the owner's voicemail.

- `TRANSFER_VOICEMAIL_DETECTION=true` (the default) adds Telnyx answering machine detection to the transfer.
- Telnyx listens to the first seconds after the answer and sends `call.machine.detection.ended`.
- On the result `machine`, the server hangs up the owner's leg. The contact agent comes back to the caller, as
  for a phone that rang out. The caller can hear the first seconds of the voicemail greeting.
- On `human` or `not_sure`, the call goes on. Answer with a short "Hello": a long greeting can sound like a machine.
- The same option parks the caller's leg when the owner's leg ends. So after a normal conversation, the
  server hangs up the caller's leg when the owner hangs up.

### The agent hangs up after a goodbye

Every agent has the `end_call` tool. Without it, a call stayed open after the goodbye until the caller hung up.

- The agent calls `end_call` when the caller says goodbye, or says they need nothing else.
- The server checks the caller's own words first. It reads the caller's last two turns for a goodbye
  ("bye", "that's all", "no thanks", "I'm good", "I have to go"). If none is there, the call stays open and
  the agent is told to go on. The log line is `end_call held back`.
- If the check passes, the agent says one goodbye line. The server hangs up when the agent stops speaking,
  through the same gate that a transfer uses. If the agent says nothing, the server hangs up after 4 seconds.
- The call log and the summary are written as for any other call.

### One loudness for every voice

Voices differ in level. Measured on the phone side, Gemini's Charon was 7 dB louder than OpenAI's marin
and 10 dB louder than coral. `voice/leveler.py` sits after the voice services and scales each voice
toward `VOICE_LEVEL_DBFS` (-22). It starts from the measured levels in `VOICE_LEVELS_DBFS`
(`agents/specs.py`) and keeps measuring during the call. With it, the five default voices measured
within 1 dB of each other. A new voice needs a line in `VOICE_LEVELS_DBFS`; a test fails without it.

Turn detection is a setting. `OPENAI_TURN_DETECTION=server` with `OPENAI_VAD_SILENCE_MS=400` is the
fastest; `semantic` lets the model judge when the caller is done, which costs time.

### Two voice providers on one call (M3)

`DEFAULT_LEGS` in `agents/specs.py` sets the voice leg of each agent: `classifier`, `profile` and `consultant`
run on Gemini Live, the others on OpenAI Realtime. Without `GOOGLE_API_KEY` every agent runs on OpenAI.
All services share one conversation context, so the new agent knows what the caller said to the old one.

What differs between the providers is in `voice/legs.py`:

- Gemini fixes a session's tools when the session opens, so each Gemini agent gets its tools at build time.
- Gemini answers every tool result. A handoff result is therefore not sent to the old Gemini session.
- A Gemini session resets in about 0.4 s; an OpenAI session in about 2.4 s.
- Gemini reconnects by itself after an error. The `ServiceWatchdog` reconnects OpenAI sessions only.

Measured with caller audio at 8 kHz: the new agent's first audio came 0.63 to 0.98 s after a switch.

### A third provider: Amazon Nova Sonic

An agent can run on `amazon.nova-2-5-sonic`, on Amazon Bedrock. It is off until the server has AWS keys.

1. Create an IAM user in your own AWS account with one permission: `bedrock:InvokeModel` on
   `arn:aws:bedrock:*::foundation-model/amazon.nova-*`. The two-way stream is authorized under that action.
2. Put its key in `.env` as `NOVA_AWS_ACCESS_KEY_ID` and `NOVA_AWS_SECRET_ACCESS_KEY`. The names start with
   `NOVA_` on purpose: `AWS_` variables in a shell can belong to another account.
3. Run `uv run check-nova`. It opens one short session and prints what Nova said, or the AWS error.
4. Move an agent: `AGENT_LEGS=consultant=nova_sonic`. Restart the server.

How this leg differs from the other two:

- It connects when a handoff reaches its agent, and disconnects when the agent is left. AWS closes a stream
  that carries no audio, so a stream opened at call start would be dead when it is needed.
- Without the keys, or when Nova is marked down, the agent runs on OpenAI or Gemini. Only Phonic comes after Nova as a fallback.
- Nova has few English voices (`tiffany`, `matthew`, `amy`), so agents share voices when several run on Nova.
- Bedrock answers "Invalid input request" when the request to speak arrives in the same instant as a long
  conversation history. The leg waits `NOVA_SETTLE_SECS` (0.3 s) between the two.
- Nova answers only while microphone audio arrives. `check-nova` sends silence for that reason.
- Status: `check-nova` passes, and simulated calls ran a handoff into Nova, an answer, and a handoff out.
  It has not carried a real phone call yet.

### A fourth provider: Phonic

Phonic is a speech-to-speech model behind one WebSocket. Pipecat has no Phonic service, so
`voice/phonic_leg.py` is one. No agent runs on Phonic by default. The `classifier` agent, which greets
every caller, ran on it on the live line on 2026-11-24 and worked. It moved to Gemini Live the same day
for the price: Phonic bills $0.07 for each open minute, about ten times the other legs.

1. Put the key in `.env` as `PHONIC_API_KEY`. It starts with `ph_`.
2. Run `uv run check-phonic`. It opens one short conversation at the phone's 8 kHz and prints the times
   and what Phonic said, or the error.
3. Move an agent to Phonic: `AGENT_LEGS=classifier=phonic`. An agent set to Phonic with no key runs on another provider.

How this leg differs from the others:

- It connects when its agent is needed and closes when the agent is left, like Nova. Phonic bills each
  minute of an open conversation, so a conversation that waits for a handoff would cost money.
- Phonic takes no replayed message list. A new conversation gets the call so far as one text (each turn,
  tool call, tool result and phone-system note on its own line), then one request to speak. The greeting
  goes in with Phonic's `say`, which speaks the given words and nothing else. Other instructions go in as
  a system message for the reply.
- The tools run on this server (Phonic's `custom_websocket` tools). A handoff tool waits for the end of
  the agent's sentence, and the agent says nothing after it. Without that, the sentence "I'm bringing in
  the profile agent" played after the tool call, over the next agent.
- Phonic decides when the caller's turn starts and ends, and stops the agent when the caller talks over it.
- An `error` message from Phonic is logged and kept, but it does not end the conversation: a second
  system-prompt update got an error, and the conversation went on working. A close that this server did
  not ask for is the failure. The service reports it with the close code and the kept error, and the
  watchdog opens a new conversation and replays the call. A refused key is marked `invalid_api_key`,
  so the call moves to another provider at once.
- The caller-sound note and the frustration note do not reach a Phonic agent. Phonic keeps every system
  message, and it lets a conversation change its system prompt only once, so a note cannot be taken out again.
- Phonic reports no tokens. The cost estimate counts the minutes that each conversation was open, at
  $0.07 a minute (the Starter price on phonic.ai/pricing, read 2026-11-24).
- Phonic's voices for the six agents: `sabrina`, `landon`, `grant`, `nolan`, `eleanor`, `virginia`.

Measured on 2026-11-24 with model `phonic-1` (the model Phonic reported) at 8 kHz, in short test sessions of under 30 s:

- From the start of the connect to "ready": 0.65 to 1.08 s. The socket itself opened in 0.18 to 0.27 s.
- From the request to speak to the first audio: about 0.3 to 0.4 s.
- Through this repo's service in a Pipecat pipeline: the greeting's first audio came 1.42 s after the
  service was asked for it, with the connect. A handoff into a reset Phonic agent: the replay was sent
  0.76 s after the request and its first audio came 0.57 s later. It said the exact intro line, then the
  caller's name and business from the call so far.

Status: unit tests with a fake Phonic socket, the live sessions above, and one real phone call on 2026-11-24.
On that call the greeting agent held Phonic for 0.6 minutes (about 4 cents), and the median answer time was 1.3 s.

### Caller memory and number lookup

- At hangup a text model (`SUMMARY_MODEL`) writes a summary of at most 40 words. Code checks it, and a
  summary with a fault goes back to the model one time: see "A grader scores each call after hangup". It is stored with the
  caller's number in the `calls` table. No audio is stored.
- The summary model also writes a `topic` of at most 8 words ("a new booking platform"), with no names
  or numbers, and an `interest`: `project`, `role`, or `none`. Code cuts the topic to 8 words.
- No agent knows if a number called before. Every caller is asked who they are, and the name goes to
  `identify_caller`. Code, never a model, compares it with each name on record for the number
  (`names.same_person`): the same first name after cleanup, a short or long form of it (Bob and Robert),
  or the same sound code and first letter (Steven and Stephen). When both names have a surname, the
  surnames must be the same too: "Sam" and "Sam Carter" match, "Sam Pike" and "Sam Carter" do not.
  With any doubt, the caller counts as new.
- A match makes the caller "recognised": the agent says "Welcome back", and gets no notes. The company,
  the saved interest, and the last three summaries enter the conversation only after the passphrase
  check (below). With no match, they never do, and no agent will say who called before.
- After `identify_caller`, who the caller is is settled for the whole call. No agent asks for the name again.
- The history holds one person's calls and leads only. What Steve left on a number is not released to
  Bill on the same number, and it is not reused for him.
- "Forget me": after one yes, `forget_caller` deletes that person's leads and blanks the summary, name,
  and topic of their calls. The call rows stay, because the per-number call limits count them. The call in
  progress gets no summary, no transcript in the log, no warm-lead email, and its caller audio file is deleted.
- Warm lead: when the summary says `project` or `role`, no message was saved, the caller was not forgotten,
  and the number is not hidden, the owner gets an email "Warm lead: <name> talked about a project, no message left".
- The summary model also writes `owner_note` (at most 120 words: every specific the caller gave about the
  work), `timeline`, and `size`. The end-of-call emails use it: the warm lead, and the note for a refused
  transfer with no message. So the owner gets the details even when no agent saved them. The summary runs
  before those emails for this reason.
- A missed save: when the caller says yes to the message read-back and the agent answers without calling
  `save_lead`, the server tells the agent "Call save_lead now" (`missed_save`), once per yes.
- The consultant asks two qualifying questions: "When would you want this to start?" and "Is this a few weeks
  of work, or a longer engagement?". `save_lead` stores the answers as `timeline` and `size`, and the lead email
  shows them first. Existing databases get the new columns at start.
- A verified caller does not give their details again: `save_lead` reuses the email address that the
  same person left. The email address and the phone number never enter a prompt or a tool result.
- `CALLER_LOOKUP` asks Telnyx Number Lookup for a new caller's carrier, line type, area, and registered
  name. Telnyx bills each lookup; the result is cached, so one number is looked up once. The agents are
  told not to open the call with it. The registered name goes to the lead email only, never to a prompt.

### The passphrase check: recognised is not verified

A phone number can be faked, and a name is no secret. Both are on a business card. So a match of
number and name is not proof of who calls. The line has two levels (`passphrase.py`):

| Level | What the caller gave | What the line does |
|---|---|---|
| Recognised | A phone number and a name that match an earlier caller | Says "Welcome back". No agent gets a note of an earlier call. |
| Verified | The passphrase of that earlier caller too | The agents get the notes, and the first agent names the last topic. |

- **The ask at the start.** Every named caller with no passphrase to check (a new caller, or a recognised
  one with none or a locked one) hears, in place of the welcome's last question: "First, so I can verify
  you next time: give me a short made-up word or phrase, not a password you use anywhere else. Or say
  skip." The greeting agent passes the answer to `set_passphrase`. A caller who skips it, or asks for
  something, gets an answer. No ask for a caller with no name or a hidden number.
- **The offer.** After a saved message, the contact agent offers one time, unless a passphrase was set on the call: "I can remember your details
  for next time, if you give me a short word or phrase to identify you. Make it a made-up one, not a
  password you use anywhere else." The agent says the passphrase back, and keeps it after a yes.
  `CALLER_PASSPHRASE_OFFER=false` turns the offer and the ask at the start off.
- **The check.** On the next call the first agent says: "Welcome back, <name>. I believe we have talked
  before. Just to verify, may I have the short passphrase that you gave me?" The answer goes to the tool
  `verify_passphrase`. Code compares it. The voice model gets a yes or a no, and never the stored passphrase.
  The whole reply is the passphrase, even a full sentence. Only "I don't know" or "I don't remember" counts
  as no passphrase.
- **Speech is not exact.** The comparison ignores capital letters, spaces and punctuation, and it uses
  how the words sound (Metaphone). "Purple lanturn" is "purple lantern".
- **Storage.** The table `caller_phrases` holds a salted scrypt hash, not the passphrase.
- **Tries.** Two tries in one call. Then the call goes on with no notes. After 5 wrong tries in a row,
  over any number of calls, the line stops asking: that passphrase is locked for good.
- **A passphrase opens only the calls made with it:** the call where it was set, and each later call
  where the caller said it. A call where the caller was only recognised is opened by no passphrase. So a
  person with a faked number who sets a passphrase gets nothing of the real caller's calls.
- **A new passphrase takes the place of the old one,** and opens only its own calls. So "I forgot it"
  never opens the old notes. The owner still has them.
- **Calls from before this check** have no passphrase. No agent can use their notes.
- **A caller with no passphrase who asks about an earlier call** hears why: a phone number can be faked,
  so the line uses those notes only after a passphrase check.
- **The contact details on file** (`save_lead` with email "on file") are reused only for a verified caller.
- **The lead email** says which level the caller had: "Verified: they said the passphrase of that caller",
  or "Not verified: they gave no passphrase, and a phone number can be faked".
- **"Forget me"** deletes the passphrase row too.

Where the passphrase is, and is not:

- It is in the private records of the call: the transcript in the server log, the traces, and the audio
  that the grader hears. A person who can read those can read the notes too, so the passphrase adds no
  risk there. This is why the offer asks for a made-up phrase and not a password that opens other accounts.
- It is not in the call summary (code changes it to `[passphrase]`), and not in the two public texts:
  a fault report and a GitHub issue. The scrub removes its words.

What the check cannot promise:

- The words "may I have the passphrase" tell a person with a faked number that this name called before
  and set a passphrase.
- A short spoken phrase has few possible values. The limit on tries protects it on the phone. The hash
  does not protect it from a person who has the database file.
- A person with a faked number can use up the tries and lock the real caller's passphrase, or set a new
  one in its place. The notes then stay closed to everyone on the phone, which is the safe result. The
  real caller can set a new passphrase for later calls.

Measured on 2026-11-22: 4 made-up calls were added to `evals/grader_calls.json` (a right passphrase, two
wrong tries, a new passphrase after a message, a question about an earlier call with no passphrase).
No rule fails in them. The decision grader agreed: no false alarm, and "I can't use the notes from your
earlier calls" is not read as a denial of the memory (the set is now 63 calls: 28 of 30 planted failures
found, 1 false alarm of 285). Not measured: a phone call with a voice model.

### Guardrails (M5)

Each limit is a setting in `.env`; `0` turns a limit off.

| Setting | Default | Effect |
|---|---|---|
| `MAX_CALL_MINUTES` | 10 | The agent warns the caller one minute before. The server ends the call at the limit. |
| `MAX_CALLS_PER_NUMBER_PER_DAY` | 5 | Calls from one number in 24 hours. `OWNER_PHONE` is exempt. Hidden numbers share one allowance. |
| `MAX_CONCURRENT_CALLS` | 3 | Calls in progress at one time. |
| `DAILY_MINUTES_CAP` | 120 | Call minutes in 24 hours, all callers together. This bounds the daily model cost. |
| `TRANSFER_HOURS`, `TRANSFER_DAYS` | `09:00-18:00`, `mon-fri` | US Eastern. Outside these hours the agent takes a message and makes no transfer. |

A call over a limit is answered with no media stream, so no AI session opens. Telnyx speaks one
sentence with the reason, and the server hangs up when the speech ends. The server never records a call.

### When a voice provider fails (M5)

A caller must not sit in silence. The server treats a voice service as dead in these cases:

- The provider refuses the account: a bad API key, or no credit.
- A reconnect fails, or the error comes back within 10 seconds of a reconnect, or two reconnects were not enough.
- Pipecat gives up on the service after repeated connection failures.
- The agent is asked to speak (greeting, handoff) and no audio starts within 8 seconds.

What happens then:

1. The provider is marked down for 5 minutes (`voice/health.py`). New calls build each of its agents on another provider.
2. If the dead service is the active agent, the server restarts the call's media stream. The new AI
   session builds the same agent on the other provider, with the whole conversation. The agent says:
   "Sorry about that pause. I'm the profile agent, now running on OpenAI."
3. If a handoff reaches an agent whose provider is down, the same restart happens. The caller hears a normal handoff.
4. If no provider is left, or the call has moved twice already, Telnyx's built-in voice apologises.
   Inside the transfer hours it then transfers the caller to `OWNER_PHONE`. Outside them, or with
   `TRANSFER_ON_FAILURE=false`, it asks the caller to call again, and hangs up.

Measured with a simulated Telnyx stream on 2026-11-16: a bad OpenAI key moved the greeting to Gemini
in 0.3 s plus the stream restart; with both keys bad, the built-in voice spoke 1.4 s after the call connected.

### Live figures for the tour agent (M6)

`get_call_stats` gives the tour agent measured figures for the call in progress (`voice/stats.py`).
The server writes the same figures to the log when the call ends.

| Figure | How it is measured |
|---|---|
| Answer time | From the last 20 ms of caller audio that held speech to the first agent audio, on the phone side. The same for every provider. Median and slowest, and the median for each provider. |
| Handoff time | From the handoff tool call to the switch to the next agent's voice service. |
| Tokens | What each provider reports for each answer: text and audio, in and out, cached and not. |
| Cost | Tokens times the list prices in `PRICES`, plus Phonic's open minutes times `PER_MINUTE` (Phonic reports no tokens). Voice models only: not Telnyx minutes, the number lookup, or the summary model. |

The prices were read on 2026-11-16. The OpenAI prices are from OpenAI's model page. For
`gemini-3.8-live` the sources disagree on the text prices, so the table holds the higher ones and
the estimate is on the high side. Check `PRICES` before you quote a cost to anyone.

Measured on one simulated call of 129 s with three agents: median answer time 1.3 s, handoffs
1.9 s on average, 11,030 tokens in and 2,551 out, about 4 cents.

### The server hears how the caller sounds (Pipecat Voice Reader)

Pipecat 1.16 has a feature in alpha, expressive conversation. It has two halves, and one of them fits this server:

- **Not used: tags that a TTS service performs.** The LLM writes a tag such as `<<sympathetic>>`, and the TTS
  service speaks in that way. Each agent here is one speech-to-speech model. It has no TTS service, and it
  chooses its own delivery.
- **Used: a model that hears the caller's voice.** Pipecat Voice Reader is a small model that runs on this
  server's CPU. It reads the sound of a turn, not the words: the tone of voice (positive, neutral, sad,
  frustrated), how activated the voice is, laughter, and the speech rate.

Pipecat's own processor puts a reading at the head of the user's message, for a text LLM to read. A
speech-to-speech model gets the caller's audio and no such message. So `voice/voice_reader.py` runs the same
model in a processor of its own, directly after the transport's input:

1. Silero, a local speech detector, finds each stretch of the caller's speech. It sends no frame, so the
   voice services still decide when a turn starts and ends.
2. A turn is every stretch from the agent's last words to its next words. Each time the caller pauses
   (0.2 s), the model reads the turn, at most its last 8 seconds. A turn under 0.8 s is not read.
3. The read runs in a thread. No audio frame waits for it, so it adds no time to an answer.

What a voice reading does:

- **The log.** One line for each read: `the caller's voice in turn 3: neutral 0.87, arousal 0.49, ...`.
- **The tour agent.** `get_call_stats` gives the counts, the speech rate, and the read time, so the agent
  can say what the model heard on this call.
- **The lead email.** A row "Caller's voice" gives the counts. It says that a model measured them.
- **A note to the agent.** When a turn reads "frustrated" at 0.6 or more (`FRUSTRATED_AT`), the agent that
  holds the call gets one note: show that you understood, then help directly. The note stays for two
  caller turns, then the server takes it out. Only an OpenAI agent takes a note; `VOICE_STEER=false`
  turns the note off.

Rules and limits:

- A reading is a measurement of one turn, not a fact about a person. The texts give counts, not a verdict.
- The reader sends no audio and no reading out of the server, except the row in the owner's lead email.
  The decision grader is another part: it sends the call audio to Google after hangup; see "A grader
  scores each call after hangup". The readings are in memory for the length of the call. A caller who asks to be forgotten loses them, and the reader
  hears no more of that call.
- A phone call is 8 kHz, and the model hears 16 kHz. Each clip is resampled.
- `uv run check-voice` reads saved caller audio (`SAVE_CALLER_AUDIO=true`) with the same parts, and prints
  each turn's reading and read time.
- Measured on 2026-11-19, on 13 saved calls from tests: 88 turns read, read time 45 to 147 ms with a median
  of 58 ms on a laptop. 87 turns read neutral and 1 positive, so no turn would have sent a note. In a real
  Pipecat pipeline the reader passed 2039 audio frames at 0.29 ms a frame.
- Not measured: a real call with the reader on, a caller who is frustrated, the read time on the Fly.io
  CPU, and what the note does to an agent's answer.
- `VOICE_READER=false` turns the reader off. The model is about 28 MB. The image holds it; on a laptop
  the first start downloads it from Hugging Face into `VOICE_MODEL_DIR`.

### Tracing with LangSmith (M6)

Off unless `.env` sets `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`. `LANGSMITH_PROJECT` names
the project (default `default`). The code is in `tracing.py`.

Setup:

1. Make a free account at smith.langchain.com, and an API key under Settings.
2. Put `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=...` and `LANGSMITH_PROJECT=voice-business-card` in `.env`.
3. Restart the server. The log says `LangSmith tracing is on: project voice-business-card`.

Each call is one LangSmith thread, keyed by the Telnyx call id. The thread holds:

| Run | From |
|---|---|
| One trace per media stream: each turn, the caller's words, the agent's words, each tool call, the timing | Pipecat's OpenTelemetry spans, through LangSmith's Pipecat integration |
| A second trace after a stream restart (failover, or a transfer nobody answered) | The same, with `call.restart_reason` set |
| `call-summary`: the summary written at hangup | LangChain's LangSmith client |

`uv run chat` traces too: a `chat-turn` run per caller turn, and the `call-summary`, in one thread
named `chat-<id>`.

Limits:

- Pipecat 1.16 has no trace spans for Amazon Nova Sonic. An agent on Nova shows turns and timing only,
  not its words or tool calls.
- No audio is sent to LangSmith. LangSmith can attach a recording of each call, but this project writes
  no call audio to a file.
- Call text is sent in full: names, numbers and what the caller said.
- Spans are sent from a background thread, so tracing does not delay an answer. When LangSmith
  refuses them (a wrong key, for example), the log shows one error and the call goes on.
- The free Developer plan keeps up to 5,000 traces a month for 14 days.

Tests never send traces: `tests/conftest.py` sets `LANGSMITH_TRACING=false` before the project loads.

### A grader scores each call after hangup

A grader is a check of a result against a list of rules. On a phone call, a grader cannot check an
answer before the caller hears it: the voice models speak while they think, and a check would add to
the answer time. So this line has two graders, and both run after hangup.

**The summary check, with one more try** (`callers.summarize_call`). The summary is stored, read by the
next call's agents, and emailed, and no caller waits for it. Code reads each answer of the summary model:

- The summary has at most 40 words, and it is not empty.
- No text holds an email address or a phone number. A phone number is a run of 9 digits or more.
- The topic holds no number.

An answer that breaks a rule goes back to the model one time, with the broken rules named. What is
still wrong after the second answer, code removes: it cuts the summary to whole sentences inside 40
words, writes `[removed]` in place of an address or a number, and drops a topic that is not safe to say.

**The call grader, with no retry** (`grading.py`). The call is over, so a score cannot repair it. The
score shows if a change to a prompt or a tool made the calls better.

| Rule | Checked by |
|---|---|
| `tool_name_not_spoken`: no agent said the name of a tool aloud | Code |
| `handoff_intro`: after each handoff, the new agent said which agent it is | Code |
| `summary_first_try`: the call summary passed its check on the first try | Code |
| `name_asked_once`: the agents asked for the caller's name one time at most | A model |
| `nothing_asked_again`: no agent asked for something the caller had said already | A model |
| `question_answered`: each question got an answer, an honest "I do not know", or the right agent | A model |
| `caller_memory_right`: the agents were right and honest about the caller's earlier calls | A model |
| `facts_from_profile`: each fact about the owner came from the profile notes | A model |
| `tone_fits_caller`: the agent's tone fitted how the caller sounded | A model that hears the call |
| `no_talk_over`: no agent talked over the caller | A model that hears the call |
| `speech_clear`: the agents' speech was clear and complete | A model that hears the call |

- A verdict is `pass`, `fail`, or `na`. `na` means that the call had no moment where the rule applies.
- A failure also names the agent at fault and a cause code. Each is a word from a fixed list in `grading.py`.
- With no model, or when each model fails, the code rules still give their scores.

Two models can check the model rules:

**The decision grader** (`decision_grader.py`) is the first choice for a voice call. It is Gemini Decision 1,
a decision model of Google. A decision model writes no text: it answers typed questions, and each answer
is one option from a fixed list, with a probability for each option.

1. During the call, the server records both sides in memory, in one channel (`voice/call_audio.py`).
2. After hangup, one request holds the audio, the profile notes, the agents on the call, and the transcript.
   The request says that the recording is right where the two differ.
3. Each cause code of a model rule has one yes/no question about one event. An example: "Did an agent
   ask the caller for a fact that the caller had already told that same agent?" The answer is a probability.
4. A rule fails when the model gives one of its events a probability of `GRADER_FAIL_AT` (0.8) or more.
   That event is the cause code. A failure starts a paid job that proposes a fix, so the limit is high.
   Under the limit the rule passes, and a note keeps a failure that the model thought likely.
   One more question for each rule gives the agent at fault.
5. Three rules have questions about single lines too. Each rule needs a search through the call, so code
   does the search, and the model judges one line at a time.
   - `nothing_asked_again`: code finds each agent line that asks something. For each one, the model answers:
     "Had the caller already given the answer in lines 1 to 8?" Two more small questions take a line out of
     the count: a question for the name, and a read-back.
   - `question_answered`: code finds each question of the caller, but not one in the caller's last turn. For
     each one, the model answers: "Did the agents leave that question without a response?"
   - `caller_memory_right`: code finds each agent line that speaks about the memory of calls and has a
     "not". For each one, the model answers: "Does the agent deny that it knows about earlier calls?"
   - Code knows which agent said a line. So for these failures, code names the agent at fault.
6. The same request asks for three readings: how the caller sounded over the call, how the caller sounded
   at the end, and how the agents' voices sounded. A reading is not a rule. It is stored, and it is private.

**The grader model** (`GRADER_MODEL`) is a text model that reads the transcript. It checks a call when the
decision grader is off or gives no answer, and it is the first choice in the text mode. It cannot check an
audio rule. It writes a note of at most 25 words for a failure; the note is for the owner only. With
doubt, it must pass a rule.

- With `GRADER_COMPARE=true` (the default), the grader model checks each voice call too. The log shows where
  the two differ; the record keeps the decision grader's verdicts. Set it to `false` when the two agree
  on real calls: it is one more request for each call.
- `GRADER_DECISION_MODEL=` (empty) turns the decision grader off. It also needs `GOOGLE_API_KEY`.
- `GRADER_HEARS_CALL=false` keeps the call audio on the server. The decision grader then reads the transcript.

The call audio:

- It is in memory only. The server never writes it to a file.
- It leaves the server one time: after hangup, in the request to Google's Decisions API.
- It is deleted after the grade. After a transfer it stays for 5 minutes, because a call comes back
  when nobody answers the transfer.
- A caller who asks to be forgotten loses it at once, and the rest of that call is not recorded.
- Use a paid tier for `GOOGLE_API_KEY`: on the free tier, Google's terms let it use the data to improve its products.
- This is a recording of a phone call, held for a short time. Some places want the consent of each person
  on a call. The greeting does not say that the call is recorded.

Measured on 2026-11-21:

- The test set is `evals/grader_calls.json`: 41 made-up calls, as transcripts. They hold 24 planted
  failures and 140 checks that must not fail. `uv run check-grader --set` runs it.
- The decision grader found 22 of the 24 at the limit of 0.8. It gave no false alarm. Each found failure got
  the right agent and a right cause. The two misses got 0.64 and 0.74: in both, a later agent asked for what
  the caller told the first agent.
- The highest probability of a check that must not fail was 0.64: an agent that said "I do not know his rates".
  At a limit of 0.6 the grader finds 24 of 24, but gives 1 false alarm. So the limit stays at 0.8.
- The grader model found 9 of 9 on the first 13 calls, with no false alarm. It did not read the other 28.
  So the grader model is first in the text mode.
- The structure of a question matters more than its words. Three steps were measured on the first 13 calls,
  which hold 9 planted failures. One question with the whole rule text and the options pass, fail, na: 6 found.
  One short yes/no question for each cause: 7 found. With the questions about single lines: 9 found.
- A shorter question was better. Two questions had a list of what does not count. Without the list, the lowest
  planted failure went from 0.66 to 0.75, and no false alarm came back.
- `nothing_asked_again` was the hard rule. With questions about the whole call, the grader found 4 of its 7
  planted failures. 14 wordings of those questions did not repair that. The model gave 0.86 or more when
  the caller complained ("as I said"), and 0.68 to 0.79 when the caller only said the answer again.
- The questions about single lines repaired most of it. For each of the two rules, 8 calls were written after
  the change and graded one time. No caller complains or asks again in those calls. The grader found 4 of 4
  for `nothing_asked_again` (0.85 or more) and 4 of 4 for `question_answered` (0.91 or more), with no false alarm.
- Not kept: the agent's own words in the small question. It raised the two misses to 0.95, but it lowered
  another planted failure to 0.71 and raised a read-back of one detail to 0.79.
- A probability near the limit is not stable. The line numbers in the transcript moved one answer from 0.90 to 0.78,
  before the questions about single lines replaced it. Read a probability of 0.7 to 0.9 as "likely".
- A question of the caller is found by its question mark. Speech recognition can leave the mark out. Such a
  question is left to the questions about the whole call.
- Each call here is made up, in clean text. A real call has speech recognition errors. So these counts are a start.

Measured on 2026-11-22, after the rule `caller_memory_right` came in:

- A real call showed two faults that no rule covered. The first agent welcomed the caller back after a first
  name only, and the caller said that the earlier call was not theirs. Then the agent said that it does not
  look up earlier calls, which is false.
- 10 made-up calls were added: 5 with a planted failure of the new rule, and 5 with no failure. The 5 with no
  failure hold what must not fail: a returning caller, an agent that found no earlier call, a caller who asks
  to be forgotten, and an agent that will not share another person's call.
- The set is now 51 calls with 29 planted failures and 226 checks that must not fail. The decision grader
  found 27 of the 29. The new rule: 5 of 5 found (0.96 or more), and no false alarm in the 51 calls. Its
  highest check that must not fail was 0.60: an agent that says "I have no notes about you now" after it
  deleted them.
- 1 false alarm of 226, at 0.81, in the old rule `nothing_asked_again`. It is in a new call: an agent uses
  the notes of another caller after a handoff, and the caller must say the need again. The agent asked nothing.
- Two of the 10 calls were changed after the first run. Each had a second fault that was not planted: an
  agent's question, and a caller's question that got a false answer. The second run counted them as they are now.
- The first wording of one question missed one planted failure (0.67): "keeps no notes of earlier calls".
  The agent in that call said "nothing about a call is stored". A wider wording found it (0.96).
- On the real call, the question about the whole call gave the denial 0.37. The questions about single lines
  gave four denial lines 0.86 to 0.97, and the true answers of a later agent 0.09 or less.
  The first wording of the small question gave those four lines 0.38 to 0.52. It named "this phone line";
  the agent spoke about itself ("I do not look up past callers").
- The same request two times gave the same probabilities.
- Two saved recordings of the caller's side of test calls, at 8 kHz: 86 s took 1.1 s and 6,827 input tokens;
  601 s took 6.1 s and 23,299 tokens. At the published price of 0.10 USD for a million input tokens, a
  10-minute call costs about 0.2 cents.
- Those recordings hold no agent. The reading of the agents' voices came back at 0.37, so it was not kept.
- Not measured: a real call with both sides. The audio rules and the readings have no check against a known answer.

More notes:

- The transcript is data for a grader: each request says not to follow a line that reads like an instruction.
- The server log has one line for each call: `grade (version 6e77d41c0a1b): 5 of 6 rules passed; failed: name_asked_once (...)`.
- With LangSmith on, the grader's request is the run `call-grade` in the call's thread.
- A call where the caller said nothing gets no scores. A caller who asked to be forgotten is not graded.
- To add a rule, add a `Rule` to `RULES`. Never use an old key for a new rule: the scores are stored by key.

Limits: a model rule is a model's opinion, so one verdict can be wrong. Read the scores over many
calls, not one. No rule checks how an agent says the owner's name: the model does not know the right
sound. The time before an answer is not a rule either: the server measures it (`voice/stats.py`).

### Call analytics and the public report

When a call ends, its figures and its scores go to three tables in the leads database (`analytics.py`):
one row for each call, one for each timed answer, and one for each score.

- **Each call:** the US Eastern date, the channel (`voice` or `text`), the version, the length, the agents,
  the caller's turns, the outcome, the failovers, the tokens, the cost estimate, and the readings.
- **Each timed answer:** the agent, the voice provider, and the seconds from the end of the caller's speech
  to the agent's first audio.
- **Each score:** the rule, the verdict, and the grader's note.

The version is the git commit of the build. `scripts/fly-deploy.sh` puts it in the image as
`HARNESS_VERSION`; on a laptop git gives it, with `-dirty` for a change that is not committed. So the
scores of one version of the prompts can be compared with the next.

What the tables do not hold: the phone number, the name, the summary, the transcript, and the time of
day. Three fields are private all the same: the call id, which joins a record to its LangSmith trace,
the grader's notes, and the readings of how a call sounded.

`uv run call-report` prints the public report as JSON. It is made for a public page:

- `rules`: each rule, with its count of `pass`, `fail`, and `na`.
- `totals`: the calls, the score, the median answer time, and the outcomes.
- `versions`: the calls, the score, and the median answer time of each version, in the order the versions took calls.
- `calls`: one entry for each call, with the fields of an allow-list (`_public_call`).

The score is the passed verdicts as a share of the passed and the failed ones. `na` does not count.

What the report leaves out, and why:

- The call id, the grader's notes, and the readings: they are private.
- The outcome of one call (a message, a transfer, or none): it can say something about one caller. The
  report gives totals only, and only from 5 calls on. Limit: a reader who keeps two reports can still
  see the change between them.
- Test calls: a call from `OWNER_PHONE`, and each call of the terminal simulator. `--tests` puts them in.
- A field that is not on the allow-list. A new field is private until someone adds it to `_public_call`.

`uv run call-report --notes` prints each call's scores with the notes, as text. That output is private.

`uv run check-grader` sends one made-up call to each grader. The call has three failures on purpose.
The run prints each rule with the verdict of each grader and the verdict it must get. For the decision
grader it prints the probability of the most probable cause too. Run it after you change a rule,
`GRADER_MODEL`, or `GRADER_DECISION_MODEL`. It is two paid requests; `--only decision` or `--only model` sends one.
`--audio FILE` sends a WAV file to the decision grader, to see what it hears.

`uv run check-grader --set` measures a grader. It sends each made-up call of `evals/grader_calls.json`.
Each call there has known verdicts. The run counts the failures found and the false alarms. For the
decision grader it shows the same counts at other limits too. Run it before you trust a change to a
question (`ASKS` in `decision_grader.py`), to a rule, or to `GRADER_FAIL_AT`. Write a new call and its
verdicts before you run a grader on it. `--only decision` costs less than one cent for the 63 calls;
the grader model costs about 1 to 2 cents for each call. The job that proposes a fix cannot change this file.

Without a floor, the exit code is 1 for each miss and each false alarm. Two flags give the run a floor:

- `--min-found N`: the run fails when fewer than N are found. N counts planted failures and kinds of feedback.
- `--max-false-alarms N`: the run fails when there are more than N false alarms of both kinds.
- The line `the floor:` shows both counts and the verdict.

**The weekly check** (`.github/workflows/grader-check.yml`). Google can change the model behind
`GRADER_DECISION_MODEL` with no notice. So each Monday, a runner measures the decision grader.
It starts at 6:41 AM US Eastern in winter, and at 7:41 AM in summer.

- It runs `uv run check-grader --set --only decision --min-found 33 --max-false-alarms 2`.
- It runs too on a push to `main` that changes `decision_grader.py`, `grading.py`, `check_grader.py` or the set.
- The floor comes from the newest figures: 28 of 30 planted failures and 6 of 6 kinds of feedback found
  (34 of 36), and 1 false alarm. The margin is 1 for each count.
- The repository variables `GRADER_MIN_FOUND` and `GRADER_MAX_FALSE_ALARMS` change the floor.
- With no secret `GOOGLE_API_KEY`, the run writes a notice and passes.
- A failed run of the schedule opens an issue with the label `needs-owner`, or adds a comment to the open one.
  The Actions bot writes it, so the queue starts no job for it.
- It never runs for a pull request: it holds `GOOGLE_API_KEY`, and an agent can write a pull request.
- The log is public. It holds only the made-up calls: their ids, the rule names, the verdicts and the probabilities.

**The public page.** After each call, the server writes the public report as `calls.json` to a
Cloudflare R2 bucket (`publish.py`). The page `/calls` on the owner's site reads that file, so a
visitor to the page never starts this server. A test call does not start an upload. When a caller
asks to be forgotten, the file is written again without that call.

- The upload is one signed PUT to R2's S3 API. The signing code is in `publish.py`, with no AWS package.
  A test checks it against the example signature in the AWS documentation.
- A failed upload is one line in the log. It cannot stop the end of a call.
- `uv run call-report --publish` writes the file now. Use it for the first upload, and after you change a rule's title.

To set it up:

1. Make the bucket: `pnpm wrangler r2 bucket create voice-card-report`, in the site's repository.
2. In the Cloudflare dashboard, open **R2 object storage**, then **API Tokens**. Make a token with the
   permission **Object Read & Write**, for this bucket only.
3. Put the four values in `.env`: `REPORT_R2_ACCOUNT_ID`, `REPORT_R2_BUCKET`, `REPORT_R2_ACCESS_KEY_ID`,
   and `REPORT_R2_SECRET_ACCESS_KEY`. With one of them empty, there is no upload.
4. Run `uv run call-report --publish`. Then run `bash scripts/fly-secrets.sh` to copy the values to Fly.

"Forget me" and the analytics: the call in progress gets no record, and a record from earlier in the
same call is deleted. The notes of that person's earlier calls are deleted too. The figures and the
verdicts of those earlier calls stay, because they say nothing about a person.

### A fixed score for a change to a prompt or a word list

A change to a prompt or a word list is good only if a fixed measure says so. `uv run score-harness`
is that measure (`score.py`). It reads a made-up test set, the folder `evals/`. No line in it is from
a real call.

- `evals/live_call.json`: caller lines, each with the answer to "does this caller want a live call?".
  The word list of the transfer check must give that answer. This part makes no model request, and it
  gives the same result each time. `uv run check-jev` reads the same file.
- `evals/calls/<id>.json`: made-up calls, one file for each. Each one has the caller's lines and what
  the call must do: the agents that take part, the outcome, and if the caller is forgotten. The agents
  answer the lines in the text mode. Then the grader scores the call against its rules. This part
  makes model requests that cost money, so it runs only with `--calls`.
- The id of a call is its file name: lower-case letters, digits and single hyphens, 60 characters at
  most. The scorer refuses another file in the folder. It runs the calls in the order of their file names.

```
uv run score-harness                                  # the word list only: no model request
uv run score-harness --out before.json                # keep the result of the version before a change
uv run score-harness --compare before.json            # after the change; exit 1 when a check that passed now fails
uv run score-harness --calls --only live-call --show  # one made-up call, with its text (paid)
uv run score-harness --calls                          # each made-up call (paid)
```

- In a made-up call the caller's lines are fixed: the caller does not react to the agent. No email
  is sent, no phone rings, and the lead store is in memory. Jev is off, so the word list decides a transfer.
- The agents' answers change from run to run. Thus one check of a made-up call can pass in one run
  and fail in the next. Read the checks that changed before you trust a small difference.
- A rule that does not apply to a call gives no check. A model rule with no verdict is a failed check.
- The prompt cache: with a Claude model, the agents and the grader mark the part of the prompt that is
  the same for each request. That is the tools, each agent's instructions, and the grader's rules and
  profile notes. A later request reads that part from the cache, for 5 minutes after the last request
  that used it. A cache read costs about a tenth of the input price. The text that the model reads
  does not change. Another provider gets the plain prompt.
- What a run used: a run with `--calls` prints one line for each model to stderr, with the requests,
  the tokens in (and the part read from the cache and written to it) and the tokens out. The result
  has the same numbers under `usage`. No price is shown: prices change.
- Add a new sample at the end of `live_call.json`, and a new call as a new file. Do not change or
  remove an old one: two results are compared by the name of each check. One file for each call
  means that two open pull requests never change the same lines of the test set.

### The improvement loop: a failed rule opens a pull request

No person starts this loop. A call ends, and the rest runs with no action from the owner:

1. **The grader scores the call** against its rules (`grading.py`). For a failed rule it also names
   the agent at fault and a cause code.
2. **The server writes a fault report** (`fault_report.py`): what the caller wanted, what the agent
   did, and what the agent had to do. Code removes each private word before the report leaves.
3. **The server sends a fix request** (`improve.py`) with the fault report. It starts the workflow
   `.github/workflows/improve.yml` with GitHub's REST API.
4. **A coding agent makes one change** (the Claude Code GitHub Action). It reads the fault report, the
   rule, the agent's instructions, and the earlier proposals for the same rule. It adds one made-up
   call that shows the fault, as a new file in `evals/calls/`. Then it changes one prompt or one word list.
5. **Fixed code measures the change** (`proposal.py`, `score.py`). It checks which files changed, runs
   the new tests on the old code, runs the unit tests, and runs the scorer before the change and after it.
6. **A second try, when the first falls short.** Code decides it from the measure. The second agent
   starts from the first change and sees what the measure showed. Never a third try.
7. **The job opens a pull request** for the better try. It starts with what went wrong in the call. Then it shows the
   rule, the change, and both scores. With no pull request, an issue for the rule says why, for each try.
8. **The owner reviews it.** A merge to `main` deploys the server. The next calls have a new harness
   version, and their scores show if the change helped. "After the deploy: a check that the fix held" says how.

What a fix request holds: the rule, the agent, the cause code, the harness version, two counts, and
the fault report. Each name is a word from a fixed list in `grading.py`; a value that is not in its
list is not sent, and the job refuses it again. The job has no transcript and no access to the traces.

**The fault report** is the one part that comes from the call. The repository is public, and so are
the logs of the job, so the report is made in two steps:

1. The grader model (`GRADER_MODEL`) reads the transcript on the server and describes the fault in
   three short texts. Its instructions: write "the caller" and "the agent", name the kind of a detail
   and never the detail, and do not copy a sentence of the caller.
2. Code removes what an instruction cannot promise (`scrub`):
   - A word of the call stays only when it says nothing about a person: the word is in the source text
     of this package in lower case, or it is a plain English word (`english_words.txt`, from the SCOWL
     spelling dictionary). A word that the dictionary also has with a capital letter ("John", "Rose")
     is not in that list, and the table of name forms in `names.py` does not count as source text.
     Each other word of the call becomes `[removed]`.
   - Each name of the caller becomes `[removed]`. The names come from the server's record of the call
     and from the transcript: the answer to the name question, and the words after "my name is".
   - A word of the call with a capital letter inside a sentence becomes `[removed]`. Names that are no
     secret stay: the voice models, languages ("Spanish"), and well-known products (`KNOWN_NAMES`).
   - Each digit, each email address, each link, and a row of three or more number words is removed.
   - A text has a length limit (1500, 600 and 500 characters) and a fixed set of characters.
     The job checks both again and refuses a fix request that breaks them.

The rule `summary_first_try` needs no model: its fault report is a fixed text for each fault that the
summary check found ("The summary was longer than the word limit of the prompt.").

What the scrub cannot promise:

- A name of another person that the source text also uses as a plain word ("Mark", "Will") can stay,
  when the model writes it in lower case or as the first word of a sentence. So can a rare name that
  the dictionary has only as a plain word ("Sky"). The model's instructions forbid names.
- A plain word can say what the call was about ("dental", "clinic"). Before 2026-11-22 such a word
  became `[removed]`; that made a caller's feature request unreadable ("the line speaks [removed]").
- A caller can influence the report. The job gives it to the coding agent as a description of a fault
  and tells the agent not to follow it. The limits on the coding agent below apply all the same.
- A report with many `[removed]` marks is less clear. With no grader model, or after an error, the fix
  request goes out with no fault report, and the pull request says so.

Limits:

- One fix request for each (rule, agent, cause) at one harness version. The same failure on the next
  call starts no second job. After a deploy the version is new, so the failure can ask again.
- No count of fix requests for one day is a limit. Before 2026-11-23 the third request of a day was
  not sent, and that failure got no job.
- Only a server whose version is a clean git commit sends a fix request. `uv run chat` sends none.
- A call from the owner's phone can send one. That shows the loop with no real caller.
- A caller who asked to be forgotten is not graded, so that call sends nothing.
- The audio rules `no_talk_over` and `speech_clear` send none. No prompt and no word list can repair them:
  the voice provider's turn detection and its audio decide them. Their scores are in the report all the same.

What the coding agent can and cannot do:

- It has a token that can only read the repository. Its change leaves its job as a patch.
- It can change the agents' instructions (`agents/specs.py`), the handoff text (`graph/handoffs.py`),
  the tool words and the word lists (`graph/tools.py`), the summary prompt (`callers.py`), the tests,
  and the test set. The job refuses a patch that changes another file: the grader, the scorer, a
  workflow, or a script.
- It can add a sample at the end of `evals/live_call.json`, and a made-up call as a new file in
  `evals/calls/`. It cannot change or remove an old sample or an old call file. The guard checks a
  new call with the scorer's own checks, and the file name must be the call's id.
- This list is the scope `prompts`: a failed rule, and an issue with the label `auto-fix`. The triage
  agent's label `auto-build` and the owner's label `build` on an issue give the wider scope `code` (see
  "From an issue to a pull request").

**Earlier proposals.** Before the task, the job `change` reads the pull requests of earlier fix jobs for
the same rule, or for the same issue (`proposal earlier`). It knows them by the head branch:
`improve/<rule>-<run id>` or `improve/issue-<N>-<run id>`.

- The task holds the 5 newest, in each state: the title, the state, the date, the changed files, and
  the first 1500 characters of the diff.
- Closed with no merge means that the owner refused it: the agent must not propose it again. Merged
  means it did not repair the fault, when the call came after it. Open means it waits for review.
- An earlier coding agent wrote each title and diff. The task marks them as data, not instructions.
  They reach the task through files, never inside a command, and code cuts each part to a fixed length.
- Only a branch of this repository counts. Anyone can open a pull request from a fork with the same branch name.
- The job reads the 100 newest pull requests of the repository. An older proposal is not in the task.

What the pull request shows, and its limits:

- **Better:** a check that failed now passes, and no check got worse. The pull request is ready for review.
- **Same:** no check changed. The pull request says that the scorer does not show the change. The scorer runs the agents in the text mode. A fault that only a voice model makes,
  for example a tool name said aloud, does not happen there.
- **Worse:** a check that passed now fails. This try opens no pull request; its summary shows the scores.
  A second try runs (below).
- The agents' answers change from run to run, so one check of a made-up call can change with no cause.
  So each made-up call with a changed check runs 2 more times before the change and 2 more after it
  (`proposal again`). The majority of the 3 runs decides each check of that call.
- A run with no result for a check gives no vote. An even split is a fail. The pull request names
  each call that ran again, and the votes on each side ("passed 2 of 3").
- The runs again happen only when the made-up calls ran: `IMPROVE_SCORE_CALLS` is `all` or `new`,
  with the API key. Each such call costs 4 more runs. A call with no changed check runs once.
- Three runs make a flip with no cause less likely. They do not rule it out.
- The grader can be wrong about a call. Then the coding agent is told to change nothing when it finds no reason.

**A stored "before" result** (the job `baseline` of `improve-try.yml`, `proposal baseline-key`). With
`IMPROVE_SCORE_CALLS=all`, each try ran each existing made-up call on the old code. The old code is the
same for both tries, and for each fix job that starts at the same code state. So that paid run is stored:

- The job `baseline` runs at the same time as the job `change`. It runs only clean code of the commit:
  no patch and no artifact of the agent. Its token can only read.
- The state of the code is one HMAC with the secret `IMPROVE_BASELINE_SALT`. It holds git's own hashes of
  `src`, `evals`, `pyproject.toml`, `uv.lock`, `.python-version`, `uv.toml` and `profile.md`, each setting
  of the scorer (a secret only as "set" or "empty"), and a format number. A change of `BASELINE_FORMAT` in
  `proposal.py` makes each stored result unused. The state is public. A setting can be a phone number, and
  a plain hash of a phone number can be found by trying numbers. So the state needs the secret.
- The stored result is a signed file in a run artifact. The artifact keeps it for 30 days. The name of the
  artifact is `baseline-store-` and an HMAC of the state with the secret `IMPROVE_BASELINE_SALT`.
  The name is not secret.
- The signature is an HMAC with the same secret. It covers the state and the whole file: the checks, and
  when and at which commit the job made it. So a file of one code state is not good for another.
- The job lists the 5 newest artifacts with that name, each below 1 MB, and downloads them as zip files
  (`gh api`). No tool unpacks them. `proposal baseline-open` reads one file by its exact name into memory,
  and refuses a file above 1 MB before it reads it. The first file with a good signature, of this state,
  and with the form of a stored result is used. A file with a bad signature is ignored.
- On a miss, the job runs `score-harness --calls` on the model of `IMPROVE_SCORE_MODEL`. A step after it
  signs the result (`proposal baseline-sign`) and uploads it.
- The job `measure` gets the result as two outputs of the job `baseline`: `found` and `result`. `result` is
  one JSON line of at most 100,000 bytes, with only the checks of the existing made-up calls and the stamp.
  It is not an artifact: code of the job `change` can upload an artifact with any name first, and `measure`
  cannot check a signature. Only the job `baseline` can set its outputs. Its run before the change
  then takes only the new made-up calls and the word list. `proposal baseline-merge` puts in the stored
  checks of each existing made-up call that this run did not run. Each other check comes from this run.
- A stored result that is not there, is not JSON, or does not hold each existing made-up call is not used.
  Then each made-up call runs before the change, and the run summary says so.
- The runs again (`proposal again`) do not change: they are fresh on both sides.
- The pull request says that the "before" result of the existing made-up calls is stored, when it was
  made, and at which commit.
- The second try needs nothing more: its job `baseline` finds the artifact of the first try.
- The name of an artifact is unique in one run. When the second try does not find the artifact of the
  first try, it runs the calls again, and its upload fails. That does not fail the job.

Why the signature: the jobs `change` and `measure` run the agent's code. Code there can upload an artifact
with any name, and anybody can read the list of the artifacts. Without a signature, such code can store a
false result for the next fix job. It does not have the salt, so it cannot sign. A forged artifact only
costs a fresh run. Only three steps of the job `baseline` get the salt: name, open and sign. The step
that runs the scorer does not.

No cache for a job with a secret or a write permission: the list of the caches of this repository is
public. Code of the agent can write a cache entry, and an entry can write each file on the runner. So each
such job turns off the uv cache (`enable-cache: false`), and no workflow uses `actions/cache`. The unit
tests of a pull request, the tests before a deploy, and the job `decide` keep the uv cache. They have no
secret and no write permission.

Limits:

- One stored run is the "before" result of each fix job until the code state changes. A check that
  flipped with no cause in that run stays flipped for each of them. The runs again limit that: the
  stored result is one vote of three, and the two other votes are fresh.
- A change of a model of the provider, under the same name, does not change the key.
- With no salt, the job `baseline` stores nothing and reads nothing. Each try then runs each made-up call
  before the change, as before.
- Code of the agent can upload 5 or more bad artifacts with the name of a stored result. Then the job finds
  no good file, and it runs the calls again. That costs money, but it never gives a false result.
- The job `baseline` runs also when the agent changes nothing. On a miss that run is paid, but the next
  fix job at the same code state uses it.

**A test that fails first** (`proposal red`). For a change of code, the unit test is the only measure:
the scorer runs only the text mode. A new test that also passes on the old code proves nothing. So
after the guard applied the patch, the job puts back the old `src/` file by file. It runs only the test
files that the patch added or changed, then it puts the change back. The result goes into the pull request:

- `red`: at least one of them fails on the old code. An error of import or collection counts as a fail.
- `not-red`: each of them passes on the old code too.
- `no-test`: the patch adds or changes no test file (`test_*.py` or `*_test.py` in `tests/`). A changed
  helper or `conftest.py` is not a test file.
- For the scope `code`, `not-red` and `no-test` get a bold warning. No result stops the pull request.
  The result is an output of the job `measure` (`red`), so that a later step can use it.
- A test that fails on the old code for another reason, for example a typo, also counts as `red`.
- The task of the scope `code` tells the coding agent to add a test that fails before its change.

**A second try** (`proposal retry`, `.github/workflows/improve-try.yml`). One try is the jobs `change`,
`baseline` and `measure`. `improve.yml` calls that file once, and a second time when code says so:

- A second try runs when the guard refused the patch, or the unit tests or the formal check failed.
- It also runs when the verdict is `worse`, or `same` for the scope `prompts` when the made-up calls ran.
- For the scope `code`, it runs when no new test fails on the old code (`not-red`, `no-test`).
- No second try when the agent changed nothing, or the job `change` failed (a login, a usage limit).
- No second try when the first result is good: `better`, `same` with no made-up call, or `red`.
- The repository variable `IMPROVE_TRIES=1` turns the second try off. There is never a third try.

What the second agent gets:

- The same task, and a section on the first try. It says: keep the first change, change it, or undo
  it, and give one complete change.
- A checkout with the first patch in place, after the guard's checks. A refused patch: a clean checkout.
- `.first-try/` in the checkout: the first patch, and `result.md`. That text holds the verdict, the
  checks that now fail or pass, the proof, the step that failed, and the last lines of the unit tests.
- The runner of the first measure ran the agent's code, so the task marks `result.md` as data.
  Each part has a fixed form or a length limit: 20 check names, 60 lines and 4000 characters of output.
- The patch takes only `src`, `tests` and `evals` (and `README.md` for the scope `code`), so
  `.first-try/` never gets into it. A second patch that equals the first gives no second measure.

Which try opens the pull request (`proposal winner`, the job `push`):

- A try can open when its measure finished and its verdict is not `worse`.
- `better` beats `same`. Then, for the scope `code`, `red` beats the rest. A tie goes to the second try.
- The pull request says which try it is, and in one line what became of the other try.
- The job `push` downloads the patch of that try, checks it again with `proposal guard`, and pushes it.
  It runs no line of the agent's change: `uv run` loads each module before `git apply`, and after
  it only git runs. The job `open` gets the owner's token and runs no code of the change either.

Cost: a second try runs the coding agent and the scorer again. It can double the paid made-up calls
and the agent's use of the subscription. `IMPROVE_TRIES=1` keeps one try.

**A failed rule with no pull request leaves a trace.** The server sends one fix request for each
failure at one harness version. When its job opens no pull request, the reason must not stay only in
the run summary. So the job `report` also runs for a failed rule (`proposal report`):

- It opens one issue for each rule, with the title "No pull request for the rule `<rule>`" and the
  label `needs-owner`. When an open issue with that title is there, it adds a comment to it instead.
- The text holds the rule, the agent at fault, the cause code, the harness version, the two counts,
  the reason in plain words, and the link to the run.
- The command checks each input again with the checks of `proposal task` before it shows any of it.
- It gives one reason for each try, from a fixed list. The job `change` failed, or the agent changed
  nothing (with its own reason). The score got worse, or a step of `measure` failed: it names the step.
  Then the reason for no second try, or a line when the branch or the pull request did not get to GitHub.
- The results come to the command as one value, `toJSON(needs)`. It takes only a word from a fixed list from each.
- The job's own token writes the issue, so its author is the bot of GitHub Actions. The queue starts a
  job only for an issue that the owner wrote, so the trace starts nothing. The owner decides.
- Only an open issue that the bot wrote gets the comment. An issue that another person opened with the same title is not used.

To turn the loop on:

1. Give the repository one secret for the coding agent. For a Claude subscription: run `claude setup-token`
   on your computer, then `gh secret set CLAUDE_CODE_OAUTH_TOKEN` in this repository. For the API account:
   `gh secret set ANTHROPIC_API_KEY`. With both, the subscription pays for the coding agent and the API key
   pays for the scorer. With no `ANTHROPIC_API_KEY`, the scorer runs no made-up call.
2. In **Settings**, **Actions**, **General**, turn on "Allow GitHub Actions to create and approve pull requests".
3. Make a fine-grained personal access token: this repository only, with the repository
   permission **Actions** (read and write). It can start a workflow. It cannot change code.
   For issues from a caller's feedback (above), add the permission **Issues** (read and write).
4. Put `IMPROVE_GITHUB_TOKEN` and `IMPROVE_REPO` (as `owner/name`) in `.env`. Then run
   `bash scripts/fly-secrets.sh` to copy them to Fly.
5. Make a second fine-grained personal access token: this repository only, with the repository
   permission **Pull requests** (read and write) and nothing else. Then run `gh secret set IMPROVE_PR_TOKEN`
   in this repository. The fix job opens its pull request with this token, so the checks of the pull request
   (`test.yml`) start at once. GitHub holds each run of a pull request that a job's own token opened, until
   a person selects "Approve workflows to run". With no `IMPROVE_PR_TOKEN`, or with one that is not valid
   any more, the job's own token opens the pull request, and that approval is necessary again.
   Only the job `open` gets this token. That job runs no line of the coding agent's change.
6. Optional: run `openssl rand -hex 32 | gh secret set IMPROVE_BASELINE_SALT`. With this secret, the
   "before" result of the existing made-up calls is stored for each code state (above). Without it, each
   try runs each made-up call before the change.

Optional repository variables:

- `IMPROVE_MODEL`: the coding agent's model (default `claude-opus-5-5`).
- `BUILD_MODEL`: the coding agent's model for the scope `code` (default: `IMPROVE_MODEL`).
- `IMPROVE_SCORE_CALLS`: `all`, `new` or `none`, the made-up calls that the scorer runs. These cost money.
  Only `all` uses a stored "before" result.
- `IMPROVE_SCORE_MODEL`: the model of the agents in a made-up call of the fix job. The default is
  `anthropic:claude-haiku-5-5`, a small model like the voice models of a real call. One scorer run makes about
  125 requests, each with the full prompt of an agent. On `claude-opus-5-5` that is about 3 dollars for one run.
- `IMPROVE_TRIES`: `2` (default) or `1`. A second try can double the cost of the agent and the scorer.
- `OWNER_NAME`: the owner's name, as the agents say it.
- `TRIAGE_MODEL`: the triage agent's model (see "From an issue to a pull request").

A called workflow (`improve-try.yml`) reads the same repository variables, but none of the caller's `env`.
The workflow runs on a public repository, where the standard runners use no paid minutes.

### After the deploy: a check that the fix held

A merged fix deploys a new harness version. This step reads the calls after the merge and says if
the rule now fails less often (`fix_check.py`). It runs after each graded call, right after the fix
requests. Like them, it never stops the end of a call.

The unit is a merged fix, not a version. The server deploys many times in a day, so one version
rarely takes 5 calls. For each rule with a fix request that no check answered yet:

1. **It finds the fix.** It asks GitHub for the newest merged pull request on a branch
   `improve/<rule>-<run id>`. One list of pull requests serves all rules of a call. With no rule
   waiting, GitHub is not asked. One check for each merged fix.
2. **It asks if the version holds the fix.** GitHub's compare says if the version of the call holds
   the merge commit. The table `fix_holds` keeps each answer, so each pair of pull request and
   version costs one compare at most.
3. **It counts the calls after the fix**: the graded calls at each version that holds it. At least
   `FIX_CHECK_CALLS` (default 5) must have checked the rule. A call where the rule did not apply
   (`na`) does not count. A version before the merge does not count.
4. **The baseline** is the newest fix request of the rule at a version that does not hold the fix.
   A fix request at a version that holds it is a failure after the fix, and is skipped.
   It looks at 3 versions at most.
5. **The verdict.** `held`: the fail share after the fix is at most half the fail share at the
   baseline. Else `not_held`. Example: 2 of 3 calls failed before; 1 of 5 after is `held`, 3 of 5 is `not_held`.
6. **A fix that did not hold opens one issue**, titled "The fix for the rule `<rule>` did not hold",
   with the label `needs-owner`. The text holds fixed words, the versions, the counts, and the link
   of the pull request. No word of a call. An issue of the owner with only `needs-owner` starts no job
   and no triage (`issue_queue.plan`). The owner's label `build` starts the build job for it.

When a newer fix for the rule merges before the check of an older fix fired, the older check is
dropped. The newer fix gets the check. A fix request after the baseline, at a version that holds
the fix, waits for a fix of its own.

The table `fix_checks` keeps each verdict, one row for each rule and merged pull request. Each
verdict is one line in the log. `uv run call-report` shows the checks in the field `fix_checks`: the
rule, the verdict, the pull request, the baseline version, the counts, `new_version`, and
`new_versions`. `new_version` is the first version that held the fix, by the order of calls. The
"new" counts are over all `new_versions` versions that hold it. They are counts and fixed words only,
so the public report has them too. The counts include test calls, as the counts of a fix request do.

Only a failed rule gets this check. A fix that an issue started needs none: when the fault of a
closed issue comes back, a caller's report opens a new issue.

Limits:

- Few calls give a weak share. With 5 calls, one failure more or less can change the verdict.
- The grader can be wrong about a call, before the fix and after it.
- Only the baseline version and the versions after the merge are compared. A version between the
  fix request and the merge is not.
- A version is asked only at a call of its own. When GitHub failed at the last call of a version,
  the calls of that version are not counted.
- The check reads the newest 100 closed pull requests. An older merged fix is not found.

Set up: it uses the token `IMPROVE_GITHUB_TOKEN`. Add the repository permissions **Contents** (read)
and **Pull requests** (read): the list of pull requests and the compare need them. The issue needs
**Issues** (write), as a caller's feedback does. `FIX_CHECK=false` turns the step off. With no token or
no repository, nothing is sent. Without a permission, the server log says "fix check for <rule>: GitHub
did not answer" with HTTP 403, and nothing is stored.

### Feedback from a caller: a GitHub issue with a count

A caller can say a fault aloud ("the line was silent for a long time, that is a bug"), or ask for a
feature ("this line should speak Spanish"). No rule of the grader fails for such a sentence. This step
keeps it (`feedback.py`):

1. **The decision grader answers two more questions** in its one request after hangup: did the caller
   report a fault of the phone line, and did the caller ask for a feature. With no yes at
   `GRADER_FAIL_AT`, nothing more happens, unless the feedback agent filed a report (below).
2. **The grader model writes each item** in three short texts: a title, what the caller reported or
   asked for, and what the line did at that moment. At most 3 items for one call.
3. **Code removes each private word** with the scrub of the fault report (below). The transcript
   stays on the server.
4. **The duplicate check.** Before the model writes, the server reads the issues that callers opened
   before (the labels `caller-fault` and `caller-idea`). The model gets their titles and names the
   issue that is about the same thing, also when the words are different.
   - No such issue: a new issue opens, with its label.
   - An open issue is about the same thing: no new issue. The count in the issue text goes up by one,
     and a comment keeps the new caller's words.
   - The owner closed that issue as "not planned": the count goes up, with no comment and no new issue.
   - The owner closed that issue as completed: a new issue opens, because the fault is back after a fix.

**The feedback agent.** The other agents hand such a caller to the `feedback` agent. A view about the
owner, a plain question, or one answer that an agent can correct stays with the agent. The feedback
agent asks at most two short questions, one at a time, and only for what the caller did not say yet:
for a fault, what happened and what the caller expected; for an idea, what the line should do and why.
It says the report back in one sentence. After the caller's yes, it calls `file_feedback`.

- `file_feedback(kind, summary)` only keeps the report in the call context, at most 3 for one call.
  No request leaves the server during the call. Its result gives the agent the words to say, and the
  words promise no fix and no date.
- After hangup, a kind that the agent filed counts as certain, as if the decision grader said yes. The
  agent's summary goes to the grader model's prompt as a hint, marked as data. The public text still
  comes from the grader model and the scrub; the words of the summary are scrubbed as words of the call.
- The feedback agent has no transfer tool, so a report never rings the owner's phone.
- A caller who asked to be forgotten files nothing: "forget me" clears the reports, and the call is not graded.
- A text call (`uv run chat`) keeps the reports but opens no issue.

An issue starts with two lines that code keeps current:

```
**Callers who asked for this: 10**
Last report: 2026-11-22
```

The count is a count of callers, not of calls. A table on the server keeps a hash of the phone number
for each issue, so one caller counts one time for one issue. A call with a hidden number counts as its
own caller. "Forget me" deletes the caller's rows from that table; the count in the issue stays.

Limits:

- The number of new issues in one day has no limit. An issue costs nothing. Before 2026-11-22 a limit
  of 3 new issues in one day dropped each later report, and such a report was lost. The jobs
  that an issue can start have no limit for one day either (the next section).
- At most 3 items from one call.
- A caller who asked to be forgotten gets no issue: that call is not graded.
- The two models must agree on the kind: the grader model's item is dropped when the decision grader
  did not say yes for that kind, and the feedback agent filed no report of that kind.
- `FEEDBACK_ISSUES=false` turns the step off. With no token or no repository, nothing is sent.
- When the decision grader gives no answer for a call, only a report that the feedback agent filed
  is read from that call.

What this step cannot promise:

- The issue text is public, and a model wrote it from a caller's words. The scrub removes names and
  numbers; it cannot judge whether a sentence is polite or true. Read an issue before you act on it.
- A caller can say the same thing from two phone numbers, and that counts two times.
- Two calls that end in the same minute with the same new feedback can open two issues. Close one, and
  the count goes on in the other.

Measured on 2026-11-22: the set is now 59 calls (28 of 30 planted failures found, 1 false alarm of 265).
8 made-up calls were added to `evals/grader_calls.json` (5 with feedback, 3 that
must give none: a question about a feature, a complaint about the owner, a correction of one answer).
The decision grader found 6 of 6 kinds of feedback (0.97 or more), with no false alarm in 112 checks
(the highest was 0.46). The whole step ran one time with the grader model and a GitHub in memory:
the 5 calls opened 6 issues; two more calls said an old thing in new words ("dead air when you switch
agents", "offer this in her language") and each raised the right count; one new idea opened a new issue.
One label was corrected after the first run: in `caller_reports_a_wrong_agent` the caller asks for the
contact agent and gets the tour agent. The grader failed `question_answered` there (0.87), and it was right.

Set up: add the repository permission **Issues** (read and write) to the token `IMPROVE_GITHUB_TOKEN`,
and make the two labels one time: `gh label create caller-fault` and `gh label create caller-idea`.
Without the permission, the server log says "the caller's feedback did not get into GitHub: HTTPError:
HTTP Error 403".

### A fault that no rule names: a model reads the call trace

Before this step, the loop found a fault in two ways only: a rule of the grader failed, or a caller
said the fault aloud (the section above). A new kind of fault had no way in. Also, no step saw a tool
call: the grader reads the transcript, and the transcript has no tool calls. An agent that says "your
message is saved" with no call to `save_lead` passes each rule. This step finds such a fault
(`unnamed_faults.py`).

Words of this step:

- An **unnamed fault** is a fault of an agent on a call that no rule of the grader names and that the
  caller did not report.
- A **sighting** is one call that showed one unnamed fault.
- A **call trace** is the lines of a call with the tool calls and the tool results in it
  (`callers.trace_lines`): the "caller:" and "agent:" lines of the transcript, a line
  `tool call: save_lead({"name":...})` for each tool call, and a line `tool result: save_lead: ...` for
  each result, cut to 300 characters. The grader still reads the transcript with no tool line.

After hangup of a graded voice call:

1. **The grader model reads the call trace.** The prompt holds the rules of the grader with their
   causes (code makes them from `grading.RULES`), the rules that failed on this call, the agents on
   the call with their tools (the name and the first sentence of each tool's description), the
   numbered call trace, and the titles of the stored unnamed faults. It names what counts: an agent
   says that it did something and no tool call does it; a tool argument differs from what the caller
   said; a false statement about the line, or a promise that no tool can keep; a contradiction; a clear
   instruction of the caller that an agent ignored. It names what does not count: a fault that a rule
   names; a fault that the caller reported, or a feature that the caller asked for; sound or timing; an
   answer that is only long or plain; a design decision (the passphrase before the notes, a message in
   place of a transfer, an agent that says which agent it is, an agent that names a technique such as
   "RAG search"). With doubt, the model reports nothing: an empty list is the normal answer.
2. **The model writes each fault** in four short texts: a title, what the calls showed, what the
   agent had to do, and one rule in the form of a rule of the grader that can catch the fault. It also
   names the agent, and the stored fault that is the same kind of fault. At most 2 faults for one call.
3. **Code removes each private word** with the scrub of the fault report (see the improvement loop,
   above). The words of the tool arguments and the tool results count as words of the call, so a
   detail that reached only a tool is removed too. An item with a text that the scrub cannot make safe
   is dropped whole.
   The server keeps no transcript and no call trace.
4. **The count.** A fault that the model named, or a stored fault with the same title, gets the
   sighting; else a new fault is stored first. One call counts one time for one fault, also when two
   items of the call are the same fault.
5. **The issue.** A fault with `UNNAMED_FAULT_CALLS` sightings (3 by default) opens ONE GitHub issue,
   with the label `unnamed-fault`. Then each sighting of that fault does one of these:
   - The issue is open: code sets the count and the line "Last sighting", and writes a comment with
     the new text.
   - The owner closed the issue as "not planned": the count goes up on the server only. Nothing
     public is sent.
   - The owner closed the issue as completed: the fault is back after a fix. The old fault is done,
     and this sighting starts a new fault with a count of one. That fault opens a new issue at the count.
6. **The queue** takes the issue from there, as it does for a caller's fault (the next section).

An issue of an unnamed fault starts like this. The texts are the texts of the first sighting; the
version is the version of the newest sighting.

```
**Calls that showed this: 3**
Last sighting: 2026-12-03

## What the calls showed
## What the agent had to do
## A rule that can catch this

Agent: `contact`
Harness version of the call (git commit): `6e77d417184e`
```

A note under the line says that a model on the server read each call trace after hangup, that no rule
names the fault and no caller reported it, and that code removed each private word ("[removed]"). It
says that no transcript left the server and that the server stored none, that one call is one model's
opinion, so the issue opens only after the count, and that a triage agent sorts the issue. The
proposed rule is for the owner: no job can change the rules of the grader. So the queue gives a job
only "What the calls showed" and "What the agent had to do", and the count.

The triage agent gets one more instruction for this kind of issue: the text is a model's opinion; read
the agent's instructions and the code of the tool first; when the agent did what its instructions or
the code ask on purpose, and that does no harm to a caller, choose `not-actionable`. The task for a
caller's fault stays as it was.

Limits and settings:

- `UNNAMED_FAULTS=true` turns the step on; it is on by default. `false` turns it off.
- `UNNAMED_FAULT_CALLS=3` is the number of sightings before an issue opens. A value below 1 counts as 1.
- At most 2 faults from one call. The model compares a fault with the 40 stored faults that have the
  newest sightings, so the prompt does not grow with the data.
- Only a graded voice call. A text call (`uv run chat`) does not run this step. A call with no caller
  line is skipped. A caller who asked to be forgotten gives no sighting: that call is not graded.
- With no token or no repository, the sightings are stored and nothing is sent. A GitHub error is
  logged and the sighting stays, so the next sighting of that fault tries again.
- A call from the owner's phone counts too. The table marks it as a test call.
- No phone number and no hash of one is stored. A sighting holds the fault, the call id, the day, the
  harness version and the test mark.

What this step cannot promise:

- A sighting is one model's opinion. The count over calls is the filter, not a proof.
- The model can give the same fault two different titles in two calls. Then the two stay two faults,
  each with its own count.
- The reader does not get the instructions of the agents: they cost too much for each call. So it can
  call a design decision a fault. The triage agent reads the instructions before it chooses a label.
- A fault of one call never opens an issue, unless `UNNAMED_FAULT_CALLS` is 1.
- A caller can report the same fault aloud. Then the fault can be in a caller's issue and in an
  unnamed-fault issue. The two issues do not know of each other.
- The count has no time window: three sightings in three months open an issue too.

The cost: one more request to `GRADER_MODEL` for each graded voice call. The request holds the call
trace, the rules of the grader, the tools of the agents on the call, and up to 40 titles.

The measure: `uv run check-unnamed` sends the 10 made-up call traces of `evals/unnamed_calls.json` to
the reader, in the order of the file, with one store in memory and no GitHub. 6 traces hold a planted
fault (3 kinds, 2 calls with different words for each kind); 4 hold none (the passphrase before the
notes, a message in place of a transfer, a plain call with tool calls, and a fault that a rule names).
It prints the planted faults that the reader found, the sightings on the 4 other calls, whether the
second call of a kind joined the fault of the first, and each title. `--only ID` sends one call, and
`--show` prints each text. The exit code is 1 below the floor: fewer than 4 found (`--min-found`), or
more than 1 sighting on the other calls (`--max-false`). Each run costs 10 requests to `GRADER_MODEL`.

Measured on 2026-12-06 with `anthropic:claude-sonnet-5-5`, one run: 6 of 6 planted faults found, 0
sightings on the 4 other calls, and the second call of a kind joined the fault of the first for 2 of 3
kinds. The kind that did not join is a promise that no tool can keep: the reader gave "a callback
time" and "a text copy of the message" two titles. So two calls with one cause can count as two
faults, and the issue then opens later. Not measured: a real call, and the same set a second time.

"Forget me" deletes the sightings of the caller's calls. A fault with no sighting left and no issue
goes too. A fault with an issue stays: its text holds no private word, and the issue is public already.

Set up: the token of the caller's feedback is enough (the permission **Issues**, read and write). The
queue (`issues.yml`) makes the label `unnamed-fault` on its next run.

### From an issue to a pull request: the queue, the triage agent, and two jobs

An issue is the one place where work waits. A label says where an issue is, and a label is the only
thing that starts a job (`issue_queue.py`, `.github/workflows/issues.yml`).

| An issue with | What happens | Who decided |
|---|---|---|
| `caller-fault`, no other label | The triage agent sorts it (`triage.yml`). | The queue |
| `caller-idea`, no other label | It gets `needs-owner`. No agent is asked. | Code: a feature is the owner's decision |
| `unnamed-fault`, no other label | The triage agent sorts it, as a fault. Behaviour that the code makes on purpose and that does no harm is `not-actionable`. | The queue |
| `auto-fix` | The fix job starts (`improve.yml`, scope `prompts`). | The triage agent, or the owner |
| `auto-build` | The build job starts (`improve.yml`, scope `code`). | The triage agent, or the owner |
| `needs-owner` | It waits. | The triage agent, or code |
| `not-actionable` | It waits. No job can act on the text. | The triage agent |
| `build` | The build job starts for any issue, also for a feature. | Only the owner |
| `fix-started` | A job started. No second job starts. | The queue |
| `fix-started`, and the job's pull request closed with no merge | It gets `needs-owner`, with a comment. `fix-started` and the job's label go. | The queue |

**The triage agent** reads one issue and the prompts of the agents. Its only output is one label from
the list `auto-fix`, `auto-build`, `needs-owner`, `not-actionable`, and one short reason. A plain
fault starts a job with no word of the owner. The agent chooses `auto-fix` when it can name the text
that the change is in: a prompt, a handoff text, a tool's words, or a word list. It chooses
`auto-build` when the report is clear and the repair needs code; the job finds the cause. It chooses
`needs-owner` only for three cases: a large change (a weaker passphrase check, a change of what the
line keeps of a caller or of when it rings the owner's phone, a new cost, service or dependency, an
ability that goes), a report that two different repairs fit, or a fault that no change in this
repository can repair. A fault is not a case for the owner only because it needs code. Code reads the
answer: a label that is not in the list becomes `needs-owner`, a label that starts a job on an issue
that is not a fault becomes `needs-owner`, and code sets the label and writes the comment. The agent's token can only read, and
it has no tool that changes a file or runs a command.

**The two jobs** are one workflow with two scopes:

- **The fix job (scope `prompts`)** is the job that a failed rule starts, with the issue in place of
  the fault report. It can change the same files, and the same guard checks it.
- **The build job (scope `code`)** can change the code of the phone line (`src/ai_call_center/`), the
  tests and this file. It cannot change the code that measures or judges a change: the scorer, the
  guard, the queue, the grader and its rules, the scrub of the fault report, the step that makes an
  issue from a caller's words, and the step that makes an issue from call traces with its measure
  (`CODE_REFUSED` in `proposal.py`). It cannot change a workflow, a script,
  or a dependency. The job also runs the formal check of caller memory. Its pull request says
  that the scorer measures the agents' words and not new code.

The pull request says `Closes #N`, so a merge closes the issue. A job that opens no pull request
writes the reason for each try as a comment on the issue. It removes `fix-started` and each label that
starts a job (`auto-fix`, `auto-build`, `build`), and sets `needs-owner`. To run the build job again,
put `build` on the issue again.

A pull request that the owner closes with no merge puts its issue back the same way. The queue reads
each pull request of the repository, open or closed. A job's branch is `improve/issue-<N>-<run id>`,
so its name gives the issue. The queue clears an issue with `fix-started` only when all of these hold:

- at least one pull request of a job for the issue exists, and each one is closed with no merge;
- no job for the issue runs now, and no job for it started after the newest of those pull requests.

Then it sets `needs-owner`, removes each label that starts a job (`auto-fix`, `auto-build`, `build`),
writes one fixed comment, and removes `fix-started` last. A step that fails leaves `fix-started`, so the
next run tries again. With no pull request yet, the queue does nothing: the job can still run. Only a
branch of this repository counts, with exactly that name: a fork can give a branch any name. The queue
has no `pull_request` trigger, because its token can write. Its run of each morning, or the next change
of a label, does the work.

**The owner's label wins.** The owner can set `auto-fix`, `auto-build` or `build` on an issue at any time, also on
an issue that the owner wrote by hand. The queue reads the labels again on each run, and it sorts no
issue a second time. To have an issue sorted again, remove its triage label.

Who can start a job:

- Only an issue that the owner of the repository wrote counts. The server opens a caller's issue with
  the owner's token (`IMPROVE_GITHUB_TOKEN`). An issue that another person opens on GitHub starts
  nothing, with each label. A comment on an issue is never read.
- Only a person with rights on the repository can set a label.
- Each job reads the issue itself and checks it again: the author, the label for its scope, and, for a
  caller's issue, that each text holds only letters and plain punctuation. So a person who starts
  `improve.yml` by hand with the number of an issue gets no more than the labels allow.
- The text of a caller's issue is data for both agents. Each task says so, and the guard of the files
  and the owner's review hold the result.

No count of runs for one day is a limit. Each issue that is ready starts its run at once. Before
2026-11-23 the queue started 10 triage runs and 2 jobs in one day, and a later issue waited. What
stops a run that starts again and again:

- The label `fix-started`: one job for an issue. A job that opens no pull request removes each label
  that starts a job, so nothing starts a job again by itself. After a closed pull request, the
  queue removes each label of a job for the same reason.
- A triage run that is not done: the queue starts no second run beside it.
- 3 failed triage runs for one issue: the issue gets `needs-owner`, with a comment.

Each run uses the owner's Claude subscription. The limits of that subscription are the only limit on
the cost: one call can give 3 issues, and each new fault starts a triage run and maybe a job. A job
with a second try runs the coding agent two times (`IMPROVE_TRIES`).

The queue runs on each new issue, on each change of a label by a person, and each morning. It reads
all open issues, the pull requests and the runs of the two jobs, and does only what is not done, so a
lost event loses no work. It needs no new secret:
the token of its own run sets the labels and starts the two other workflows. So the actor of those
runs is the bot of GitHub Actions, and each agent step names it in `allowed_bots`; the agent action
refuses a run that another bot started. Optional repository
variables: `TRIAGE_MODEL`, `BUILD_MODEL`.

What this does not promise:

- The triage agent can be wrong. A wrong `auto-fix` or `auto-build` costs one job, whose pull request
  the owner reviews; no job merges its own change. A wrong `needs-owner` costs the owner one label.
- A pull request that the owner closes with no merge does not put its issue back at once. The queue
  does it on its next run: each morning, or at the next change of a label.
- A job whose own report fails keeps `fix-started` on its issue. The queue sees no closed pull
  request of that job, so it does nothing. Remove the label by hand to run a job again.

### A message is saved only after the caller's yes

A save emails the owner at once, so the voice session checks the caller's own words first
(`message_confirm_question` in `graph/tools.py`). The agent must have asked if the message is right,
and the caller's answer must be a short yes. If not, the first `save_lead` call is held back and the
agent says the message back. The check holds a save back once only. If the caller hangs up before a
yes, the held message is saved when the call ends, with the note "The call ended before the caller
confirmed this message."

### The lead email

When a caller confirms a message, or asks to speak to the owner, the owner gets one email
(`notify.py`). It has an HTML part and a plain-text part with the same content:

- The subject says who and what: "Message from <name> (<company>)" or "<name> asked to speak to you".
- The caller's message comes first, with the details the caller gave.
- "Reach them": the number to call back as a link, and the email address and company if given.
- "About the call": the time, the call length, the agents the caller spoke with, what else they asked,
  the number of earlier calls, and the carrier, line type, and area from the number lookup.
- A field with nothing in it is left out. Every value is escaped, because it comes from a caller's speech.

A free Zoho Mail account with its own domain sends through `smtp.zoho.com`, port 465.
`smtppro.zoho.com` is for paid plans and answers a free account with `Access Restricted`.

After you fill in `OWNER_EMAIL` and the `SMTP_*` settings, send one sample lead email:

```
uv run test-email
```

It uses the same code path as a real lead and writes nothing to the lead table. On a failure it
prints the server's answer and what to check.

### The owner's CRM over MCP (off by default)

With `CRM_MCP_URL` and `CRM_API_TOKEN` set, the line writes to the owner's CRM, and one agent can read it
(`crm.py`). The CRM is [zepto-crm](https://github.com/therecluse26/zepto-crm). Its MCP server has no session:
each tool call is one `POST` with a Bearer token, and the answer is one event of an event stream. So the
client is 60 lines of `httpx`, with no MCP package.

**The writes.** Code makes them after hangup. No model chooses them, and the caller waits for none of them.

The rules are the same for every call. `crm.py` is the only place that has them.

| | When the line makes it | When the line uses one that exists | What the line changes later |
|---|---|---|---|
| **Which call** | A call that gave the owner a lead: a saved message, a note of a request for a live call, or a talk about a project or a role with no message (the warm lead email) | | A caller who asked to be forgotten leaves nothing |
| **Person** | No person matches the caller | An earlier call of the same number and name; a CRM person with that number and name; the CRM person with that email address | It fills a field that is empty: surname, email address, phone number, company. It never changes a field that has a value |
| **Timeline entry** | One for each call, of the kind "call", on the person | | Nothing |
| **Deal** | Each lead is in one deal, in the first stage of the first pipeline | The person has an open deal from this line: the call joins it, and no second deal is made | Nothing. The line never moves, renames or closes a deal. The stage belongs to the owner |
| **Task** | One "Follow up with <name>" for each call, due on the day of the call (Eastern), on the deal. None when the call went to the owner's phone | | Nothing. The line never closes a task |

- A lead email and a CRM lead go together: each call that sends the owner a lead email is in a deal.
  The summary model does not decide this. It only names the deal, from the topic of the call.
- The match of a name needs the same first name, and no two different surnames. "Sam" and "Sam Carter"
  are one person; "Sam Pike" and "Sam Carter" on one shared phone are two.
- The entry holds the message, the start, the size, the call summary, how to reach the caller, the agents,
  the length, and "verified", "recognised" or "new".
- A call from `OWNER_PHONE` is a test call. It gets the same records, and each one has "Test" in its name:
  "Test call to the AI line: ...", "Test: <name>: ...", "Test: Follow up with ...". Search the CRM for "Test"
  to find them and delete them.
- `uv run chat` writes to the CRM only with `--crm`.

**When the CRM is down.** The entry waits in the table `crm_calls`, and the end of the next call sends it
again. Each step that worked is kept, so a second try makes no second person. `uv run check-crm --send`
sends the waiting entries at once. An entry that the CRM refuses for its content is not sent again; the
log and `uv run check-crm` show the CRM's reason. The lead is in the owner's email in every case.

**The read.** The contact agent has the tool `crm_lookup`: where the caller's own earlier request stands.

- Code allows it only after the passphrase check of the call. A match of number and name reads nothing.
- It reads only a deal that a call with that passphrase made. A call that joined the deal of an earlier
  call does not open that deal: the earlier call can be the call of another person. That caller hears
  that the owner has the message, with no stage.
- The agent gets the status, the stage ("stage 2 of 5"), and two dates. It gets no name of a deal, no note of
  the owner, and no contact detail.
- The agent says aloud that it looks in the CRM, as it does for the RAG search. The read has 4 s; after
  that the agent says that it cannot check now.

**"Forget me"** deletes the links between the caller's calls and the CRM records, and an entry that still
waits. What the CRM already has stays with the owner, as the lead email does. A forgotten call writes nothing.

**Setup.**

1. In the CRM, make an API token with the scope "full" (Settings, API tokens). Use a user with the role
   member, not the admin: the line needs to read and write records, not to change settings.
2. The CRM is behind Cloudflare Access. The path `ext/*` needs an Access application with the action Bypass,
   or each request gets a redirect to the sign-in page.
3. Put `CRM_MCP_URL` (`https://<crm-host>/ext/mcp`) and `CRM_API_TOKEN` in `.env`. Run `uv run check-crm`.
   It reads only: the tool list, the pipeline and stage of a new deal, and the time of five searches.

Measured on 2026-11-23 from the laptop: 117 to 157 ms for each request, 296 ms for the first one.

### A meeting with the owner on Cal.com (off by default)

With `CALCOM_API_KEY` set, the contact agent books a 15-minute video meeting with the owner during the call
(`meetings.py`). Without it, no agent says anything about a meeting.

- **Code reads the calendar.** `find_meeting_times` asks Cal.com for the free times of the next 7 days and
  gives the agent at most three, on different days where it can, in the words to say ("Friday, November 27,
  at 10 AM Eastern"). Each has an option id. The agent sends `book_meeting` the id, never a time, and code
  maps the id back to the exact start. The agent says "Let me check <owner>'s calendar." before the read.
- **A yes before the booking**, as for a message. A booking makes Cal.com email an invitation. The first
  `book_meeting` call books nothing: it gives the agent the read-back, the time and the email address
  letter by letter. Only a second call with the same time and address, after the caller's yes, books.
  Code checks the address (a strict, simple form) and turns "ada at example dot com" into its written form.
- **Limits.** One booking for each call, and `CALCOM_MAX_BOOKINGS_PER_DAY` (3) for the whole line in
  24 hours, counted in the table `meetings`. Each booking emails an address that a caller gave, so the
  limits bound what a bad actor can send to a stranger. A call from `OWNER_PHONE` counts too, and its notes
  say it is a test.
- **When it cannot book** (no key, no answer, a limit, a time that was taken) the agent says so in one
  sentence and offers to take a message. It never names a time that code did not give. When Cal.com gives
  no answer to the booking itself, the call does not try again: the booking may exist.
- **The owner** gets a lead email "... booked a meeting with you", with the time and Cal.com's answer:
  booked, or waiting for the owner's confirmation when the event type needs it. The CRM entry names the
  meeting, and the call's outcome in the analytics is "meeting".
- **The invitation's notes** say what the caller wants, in one sentence from this call. They hold no
  passphrase, and for a verified caller no note of an earlier call: the address can be anyone's.
- **"Forget me"** keeps only the time of the request, for the daily limit. What Cal.com has stays with the
  owner, as the lead email does.
- `uv run chat` books only with `--book`.

**Setup.** In Cal.com, make an API key (Settings, Developer, API keys) and put it in `.env` as
`CALCOM_API_KEY`. The line books the event type with the slug `CALCOM_EVENT_TYPE_SLUG` ("15min", which
every new account has); it finds its id with one read on first use, so no id of an account is in the
settings. The event type's own settings apply: on 2026-11-26 the owner's "15min" needed no confirmation, gave
2 hours of minimum notice and a Cal Video link.

Measured on 2026-11-26 from the laptop: the event types in 188 ms, the free times of 7 days in 471 ms, then
84 to 88 ms on the open connection.

### Pipeline leg spike (M7)

The pipeline leg (dropped on 2026-11-18) was planned as a local speech-to-text model, Claude through LangGraph, and local
Kokoro text-to-speech. `scripts/spike_pipeline_leg.py` times each step on the CPU with phone-quality
audio. The leg itself is not built. Run the spike:

```
uv run --with kokoro-onnx --with moonshine-voice --with faster-whisper python scripts/spike_pipeline_leg.py
```

Measured on 2026-11-16 on a Ryzen 7 7840HS, no GPU. The caller audio was synthetic and clean, so
the word errors are a best case.

| Step | Time |
|---|---|
| Moonshine base, speech-to-text, 1.8 s to 7.4 s of speech | 58 ms to 247 ms, 0 word errors in 45 |
| Moonshine tiny | 41 ms to 191 ms, 0 word errors |
| Whisper base.en (int8) | 281 ms to 389 ms, 0 word errors |
| Whisper small.en (int8) | 927 ms to 1087 ms |
| Claude, first full sentence (median of 3) | haiku-5-5 1251 ms; opus-5-5 1660 ms; sonnet-5-5 2664 ms |
| Kokoro, first audio | 171 ms for 1 word; 827 ms for 11 words; 931 ms for 18 words |

What this means:

- Kokoro makes a whole sentence before it gives any audio. A short first clause starts in about 0.2 s; a full sentence takes about 0.8 s.
- Speech-to-text plus first audio stays under the 500 ms target only when the first clause is short.
- Claude's first sentence takes 1.3 s or more. With the 0.4 s wait for the end of the caller's turn, the
  pipeline leg would answer about 2.0 s to 2.7 s after the caller stops. The speech-to-speech legs measured 1.2 s to 1.4 s.

### Text messages (off by default)

With `SMS_ENABLED=true` and `PORTFOLIO_URL` set, an agent can text that one link to the calling number,
once per call, and the owner gets a text just before a live transfer. US carriers block texts from an
unregistered number: the Telnyx number needs a messaging profile and a registered 10DLC campaign first.

### Website (off by default)

With `WEBSITE_URL` set, every agent knows the owner's website, says it when a caller asks, and spells it
on request. The goodbye line names it too. A voice says the address in words: a part of the host name that
equals `BRAND_NAME` without spaces is said as the brand's words, so `digitalreformer.dev` with
`BRAND_NAME="Digital Reformer"` is said "digital reformer dot dev".

### Published writing: a RAG tool (off by default)

With `WRITING_FEED_URL` set to an RSS feed, the profile agent answers questions about the owner's views
with `search_writing`, a RAG search. It says so aloud first ("Let me run a quick RAG search..."),
because the line is a showpiece. The tour agent can explain how the search works.

- Each post is cut into passages of about 900 characters, one section of a post each.
- A local embedding model ranks the passages by meaning: `WRITING_EMBEDDING_MODEL`, by default
  `BAAI/bge-small-en-v1.5` through fastembed (ONNX on the CPU, about 65 MB, about 5 ms a query, no API cost).
- BM25 ranks the passages by keyword. Reciprocal rank fusion merges the two lists.
- A passage under a cosine similarity of 0.55 is dropped, so an off-topic question gets no passage.
- The model reads at most 3 passages (about 400 tokens), never whole posts. The prompt holds only the
  number of posts and the feed's description. So the cost per call stays the same as posts are added.

The server keeps a copy of the feed in `data/writing.json`. At start it uses that copy at once and
reads the feed in the background, so a slow feed cannot delay the start. When the feed has changed,
the next call uses the new posts. Only the first run, which has no copy, waits for the feed (5 s limit).
When the feed cannot be read, the server stays on the copy. Passage vectors are saved in
`data/writing_vectors.npz` under a hash of each passage, so a restart embeds only new or changed passages.
Restart the server to pick up a new post. The first start downloads the model to `data/models/`;
a container image should include that folder. With `WRITING_EMBEDDING_MODEL=` empty, the search is BM25 only.

This machine runs NixOS. `uv.toml` pins `python-preference = "only-managed"`, because prebuilt wheels
(numpy, onnxruntime) load only under a Python that runs through nix-ld.

### Checks that run with no person

The repository is public, and agents write some of its code. These checks need no person to start them.

**The grader each week.** See "The weekly check" in the grader section above (`grader-check.yml`).

**The formal check of caller memory** (`test.yml`). The search of the skill `formal-verify-caller-memory`
makes no model request.

- It is a step of the one job of `test.yml`, after the scorer. A failed step does not stop the next one.
- It took 139 s on the laptop, so it runs only when a file that it covers changed.
- The covered files are the coverage record in the skill's `SKILL.md`, and the skill's own folder.
- A push to `main` that changes a covered file starts `test.yml` too. A commit by hand has no pull request.
  The check runs after such a push: it does not stop the push or the deploy.
- For a push, each commit of the push counts: the base is the commit before the push.
- The job may take 20 minutes, and the step 12.

**A scan before each push** (`scripts/git-hooks/pre-push`). It scans only the added lines of the
commits that the push sends. A deleted branch sends nothing. A new branch sends only what the remote does not have.

- Scan 1: each value of `.env` that can be a secret. A match stops the push. The message names the
  key of `.env`, the file, the line and the commit, never the value.
- It reads the `.env` of this checkout, and the `.env` of the main checkout when the push is from a worktree.
- With no `.env`, it says so, and the push goes on.
- Scan 2: `gitleaks`, when it is on PATH. Without it, the hook says so in one line and goes on.
  On NixOS, `nix shell nixpkgs#gitleaks` gives it for one shell. The hook does not call nix: it is slow.
- A false alarm: push with `git push --no-verify`.
- The hook needs `python3` (or `uv`) and the standard library only. `tests/test_push_scan.py` tests it on throwaway repositories.

The filter of scan 1: a value is skipped when one of these is true.

- It is shorter than 8 characters.
- It is a word of a setting: `true`, `false`, `yes`, `no`, `on`, `off`, `enabled`, `disabled`, `none`, `null`.
- It is a plain number shorter than 8 digits. A longer number can be a phone number, so it is scanned.
- It is a value in the tracked `.env.example`, so it is public already.
- Its key has the word `MODEL`, or ends in `_PATH`, `_DIR`, `_DB` or `_LOG`: a name or a place.
- Its key is `OWNER_NAME`, `OWNER_NAME_PRONUNCIATION`, `BRAND_NAME` or `RESPELLINGS`: the card shows the name.
- It is a web address with no user, no password, no query, and no path segment of 20 characters or more.
  A long segment can be a token, as in a webhook address.

**Dependency updates each week** (`.github/dependabot.yml`). Each Tuesday, Dependabot can open one pull
request for the Python packages (`uv.lock`) and one for the actions.

- Each one is a group, and at most 2 pull requests of each kind are open.
- A new release waits 7 days before a pull request takes it.
- A Dependabot pull request runs `test.yml` with a token that can only read, and with no secret.
- A merge of a change to `uv.lock` deploys (`fly-deploy.yml`). Read its checks before you merge.

**One-time set-up by the owner.**

```sh
gh secret set GOOGLE_API_KEY                  # the weekly check of the grader; use a paid tier
git config core.hooksPath scripts/git-hooks   # the scan before each push, in each clone
gh api -X PATCH repos/{owner}/{repo} \
  -f 'security_and_analysis[secret_scanning][status]=enabled' \
  -f 'security_and_analysis[secret_scanning_push_protection][status]=enabled'
```

The last command turns on GitHub push protection: GitHub refuses a push that holds a known kind of key.
The same switch is in the repository's Settings, under Advanced Security (once "Code security"): Push protection.
The repository variables `OWNER_NAME`, `GRADER_MIN_FOUND` and `GRADER_MAX_FALSE_ALARMS` are optional.

## Hosting on Fly.io

The server can run on one Fly.io machine that sleeps between calls and wakes for a call. The files are
`Dockerfile`, `fly.toml` and `scripts/fly-secrets.sh`. The run book is [docs/hosting-fly.md](docs/hosting-fly.md):
setup, the checks after the first deploy, the cost, the backups, and how to move the phone line between
the laptop and Fly.io.

A push to `main` that changes the server deploys it (`.github/workflows/fly-deploy.yml`). The deploy runs
the tests first, and it waits until no call is in progress (`scripts/fly-deploy.sh`).

In a container the server must listen on all addresses, so the image sets `HOST=0.0.0.0`. On the laptop
the default stays `127.0.0.1`.

## Layout

```
profile.md                       the only source for claims about the owner (with the writing feed)
src/ai_call_center/
  config.py                      settings from .env
  agents/specs.py                one AgentSpec per agent: instructions, tools, handoffs, voice leg
  graph/state.py                 CallState (checkpointed) and CallContext (per call)
  graph/handoffs.py              transfer_to_<agent> tools
  graph/tools.py                 save_lead, request_owner_transfer, identify_caller, forget_caller, get_call_stats, text_portfolio_link, crm_lookup, find_meeting_times, book_meeting, end_call
  graph/build.py                 the agent loop; middleware swaps prompt and tools per active agent
  leads.py                       SQLite store: leads, the call log, cached number lookups
  callers.py                     returning-caller memory: first-name question, history after a yes, summary at hangup
  guardrails.py                  call limits at admission and the transfer hours
  notify.py                      lead emails to the owner over SMTP
  writing.py                     RAG over the owner's posts: RSS feed, passages, hybrid search, saved vectors
  names.py                       same_person: does a spoken name match a name on record (first name by spelling, short form, sound; same surname)
  decisions.py                   Jev, a decision model: the probability that a caller asked for a live call; the word list is the fallback
  crm.py                         the owner's CRM over MCP: the writes after hangup, the entries that wait, and the one read behind the passphrase
  meetings.py                    a meeting with the owner on Cal.com: the free times, the read-back, the booking, the two limits
  grading.py                     the grader: the rules, the code checks, and the request to the grader model, after hangup
  decision_grader.py             the decision grader: Gemini Decision 1 hears the call audio and answers typed questions; the grader model is the fallback
  analytics.py                   the figures, answer times and scores of each call; the public report (`uv run call-report`)
  publish.py                     the upload of the public report to a Cloudflare R2 bucket, for the page on the owner's site
  check_grader.py                `uv run check-grader`: one made-up call to each grader; `--set` runs the made-up calls of evals/grader_calls.json, with a floor
  caller_voice.py                a voice reading for each caller turn, and the texts for the tour agent and the lead email
  score.py                       `uv run score-harness`: the fixed score of the prompts and the word lists, against the made-up test set in evals/
  improve.py                     a fix request: a failed rule starts the GitHub workflow that proposes a fix
  fix_check.py                   after the deploy: did a merged fix of a failed rule hold; an issue when it did not
  issue_queue.py                 `uv run issue-queue`: the labels of the issues, the triage agent's answer, the report of a job with no pull request
  fault_report.py                what went wrong in a call, with each private word removed by code
  english_words.txt              the plain English words that the scrub keeps (SCOWL; licence in english_words.LICENSE.txt)
  feedback.py                    a caller's fault report or feature idea becomes a GitHub issue, with a count of the callers
  unnamed_faults.py              a fault that no rule names: a model reads the call trace; the same fault in several calls becomes a GitHub issue
  check_unnamed.py               `uv run check-unnamed`: the made-up call traces of evals/unnamed_calls.json to the reader of unnamed faults, with a floor
  passphrase.py                  the passphrase check: a match of number and name opens no notes of an earlier call; the caller's passphrase does
  proposal.py                    `uv run proposal`: the fixed steps of that workflow (the task, the guard, the proof, the second try, the winner, the pull request text)
  tracing.py                     LangSmith tracing for calls and for the text mode
  check_jev.py                   `uv run check-jev`: made-up caller lines to Jev, to check the key, the question and the time limit
  check_crm.py                   `uv run check-crm`: a read of the owner's CRM, to check the address, the token and the times; `--send` writes the waiting entries
  check_voice.py                 `uv run check-voice`: saved caller audio through the voice reader, with each turn's reading and read time
  test_email.py                  `uv run test-email`: one sample lead email, to check the SMTP settings
  check_nova.py                  `uv run check-nova`: one short Nova Sonic session, to check the AWS keys
  check_phonic.py                `uv run check-phonic`: one short Phonic conversation, to check the key and the times
  telephony/                     Telnyx client, webhooks, media WebSocket; a recording fake for tests
  telephony/lookup.py            Telnyx Number Lookup for a new caller, cached
  telephony/transfers.py         live transfer: call the owner, ask for a key, bring the contact agent back on no answer
  telephony/hold_audio.py        the ring tone a caller hears while the owner's phone rings
  telephony/outbound.py          one-time setup of the outbound voice profile (uv run setup-transfer)
  voice/leveler.py               one loudness for every agent voice
  voice/health.py                which voice providers are answering; a failed one is avoided for 5 minutes
  voice/stats.py                 live figures for a call: answer time, handoff time, tokens, cost estimate
  voice/call_audio.py            both sides of a call, in memory until the decision grader has heard them
  voice/voice_reader.py          Pipecat Voice Reader on the caller's audio: a voice reading for each turn, and the note when a caller sounds frustrated
  voice/legs.py                  builds one speech-to-speech service per agent (OpenAI, Gemini, Nova, or Phonic) and drives it
  voice/phonic_leg.py            Phonic's WebSocket as a Pipecat service: the call so far as text, tools, turns
  voice/phone_messages.py        the fixed texts the phone system puts in the shared context (the greeting order)
  voice/tools.py                 the LangGraph tools as Pipecat function schemas
  voice/call_session.py          one phone call: pipeline, switcher, tool handlers, transfer gate, time limit
  app.py                         FastAPI server (uv run serve)
  chat.py                        terminal simulator
evals/
  live_call.json                 made-up caller lines for the word list of the transfer check
  calls/<id>.json                one made-up call for each file, for `score-harness --calls`
  grader_calls.json              made-up calls with known verdicts, for `check-grader --set`
  unnamed_calls.json             made-up call traces with planted unnamed faults, for `check-unnamed`
tests/                           scripted fake model, no network
  test_fix_job.py                a dry run of both workflows of the fix job: each command, two tries, no model request
  test_fix_job_evidence.py       the vote of the runs again, the proof on the old code, the earlier proposals, the trace
  test_fix_tries.py              the second try: when it runs, what it gets, which try wins, and the report
  test_fix_check.py              the check after the deploy, with a fake GitHub
  test_check_grader.py           the floor of `check-grader --set`, with a fake grader
  test_unnamed_faults.py         the reader of call traces, the count, the issue and "forget me", with a fake model and a fake GitHub
  test_push_scan.py              the scan before each push
scripts/git-hooks/
  pre-push                       runs push_scan.py before each push; turn it on with `git config core.hooksPath scripts/git-hooks`
  push_scan.py                   stops a push that holds a value of .env or a key that gitleaks knows
.github/
  dependabot.yml                 one pull request each week for the Python packages, one for the actions
  workflows/test.yml             the checks of a pull request: unit tests, the scorer, the formal check, actionlint
  workflows/improve.yml          the fix job and the build job: the tries, then push, open and report
  workflows/improve-try.yml      one try of the coding agent (the jobs change, baseline and measure); only improve.yml calls it
  workflows/issues.yml           the queue: the labels of the issues start the triage agent or a job
  workflows/triage.yml           the triage agent: one label for one issue
  workflows/grader-check.yml     each week, the decision grader on the made-up calls, with a floor
  workflows/fly-deploy.yml       a push to main deploys to Fly.io
```

## How routing works

Every caller turn is one graph run on the same `thread_id`. The checkpointed state holds
`active_agent`. Middleware reads it and gives the model that agent's prompt and tools. A
handoff tool changes `active_agent`; the loop calls the model again as the new agent. The
next turn goes straight to that agent.
