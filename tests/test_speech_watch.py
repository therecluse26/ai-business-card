"""The check that an agent asked to speak was heard (`SpeechWatch`, used by `expect_speech`).

Call of 2026-11-28: Nova Sonic called the handoff tool and then spoke a sentence. The switch to
the contact agent on OpenAI came while that sentence played, and Nova was disconnected before its
turn ended. OpenAI's audio came 2.7 s later and played in the same stretch of speech, so the output
transport sent no new BotStartedSpeakingFrame. The old check waited for that frame: after 8 s it
marked OpenAI down for 300 s and moved the call to Gemini, which cut the contact agent off.
"""

from __future__ import annotations

import asyncio

import numpy as np
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    EndFrame,
    Frame,
    ManuallySwitchServiceFrame,
    OutputAudioRawFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.llm_switcher import LLMSwitcher
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from ai_call_center.voice.call_session import SpeechWatch

RATE = 8000
OLD, NEW = 1000, 3000  # the sample value of each agent's audio, to tell them apart on the phone


class FakeVoice(FrameProcessor):
    """A voice service that pushes the frames of a spoken answer, as the realtime services do."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)

    async def say(self, secs: float, level: int, *, end: bool = True) -> None:
        await self.push_frame(TTSStartedFrame())
        chunk = np.full(int(RATE * 0.02), level, dtype=np.int16).tobytes()
        for _ in range(int(secs / 0.02)):
            await self.push_frame(TTSAudioRawFrame(audio=chunk, sample_rate=RATE, num_channels=1))
        if end:
            await self.push_frame(TTSStoppedFrame())


class Phone(BaseOutputTransport):
    """The output transport with a phone that plays each frame in real time, as Telnyx does."""

    def __init__(self) -> None:
        super().__init__(TransportParams(audio_out_enabled=True))
        self.levels: set[int] = set()

    async def start(self, frame) -> None:
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        self.levels |= set(np.frombuffer(frame.audio, dtype=np.int16).tolist())
        await asyncio.sleep(len(frame.audio) / 2 / frame.sample_rate)
        return True


class Starts(FrameProcessor):
    """Counts the BotStartedSpeakingFrame the transport sends: what the old check waited for."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame) and direction == FrameDirection.DOWNSTREAM:
            self.count += 1
        await self.push_frame(frame, direction)


class DropAudio(FrameProcessor):
    """A fault in the pipeline: the audio of the voice services goes no further."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if not isinstance(frame, OutputAudioRawFrame):
            await self.push_frame(frame, direction)


async def handoff_while_the_old_agent_speaks(new_says, *, lose_audio: bool = False):
    """The old agent speaks and never ends its turn. The switch comes while its audio plays, and
    then `new_says(new)` runs. Returns what the watch saw, the phone, and the start count before
    the switch and at the end."""
    old, new = FakeVoice(), FakeVoice()
    switcher = LLMSwitcher(llms=[old, new])
    phone, starts, speech = Phone(), Starts(), SpeechWatch()
    pipeline = Pipeline([switcher, *([DropAudio()] if lose_audio else []), phone, starts])
    worker = PipelineWorker(pipeline, params=PipelineParams(audio_out_sample_rate=RATE), observers=[speech], cancel_on_idle_timeout=False)
    started = asyncio.Event()

    @worker.event_handler("on_pipeline_started")
    async def _started(_worker, _frame) -> None:
        started.set()

    async def call():
        try:
            await asyncio.wait_for(started.wait(), 2.0)
            await old.say(0.6, OLD, end=False)  # Nova after its handoff tool call; it is disconnected before the turn ends
            await asyncio.sleep(0.1)
            await worker.queue_frames([ManuallySwitchServiceFrame(service=new)])
            for _ in range(100):
                if switcher.strategy.active_service is new:
                    break
                await asyncio.sleep(0.01)
            before = starts.count
            watched = speech.watch(new)  # as expect_speech does, just before the new agent is asked to answer
            await asyncio.sleep(0.2)  # the new provider's time to first byte; the old audio still plays
            await new_says(new)
            await asyncio.sleep(1.0)  # all audio has played
            return watched, before
        finally:
            await worker.queue_frame(EndFrame())

    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    _, (watched, before) = await asyncio.wait_for(asyncio.gather(runner.run(), call()), 10.0)
    return watched, phone, before, starts.count


async def test_the_new_agent_is_heard_when_its_audio_follows_the_old_agents_without_a_gap():
    async def answer(new: FakeVoice) -> None:
        await new.say(0.4, NEW)

    watched, phone, before, after = await handoff_while_the_old_agent_speaks(answer)

    assert NEW in phone.levels  # the caller heard the new agent
    assert before == 1 and after == 1  # and the transport sent no new BotStartedSpeakingFrame for it
    assert watched.sent and watched.heard  # the watch sees the new agent speak


async def test_the_old_agents_audio_does_not_count_for_a_new_agent_that_is_silent():
    async def silent(_new: FakeVoice) -> None:
        return None

    watched, phone, _, _ = await handoff_while_the_old_agent_speaks(silent)

    assert OLD in phone.levels and NEW not in phone.levels
    assert not watched.sent and not watched.heard  # the provider sent nothing: its fault


async def test_audio_that_the_provider_sent_and_that_did_not_play_is_no_fault_of_the_provider():
    async def answer(new: FakeVoice) -> None:
        await new.say(0.4, NEW)

    watched, phone, _, _ = await handoff_while_the_old_agent_speaks(answer, lose_audio=True)

    assert NEW not in phone.levels
    assert watched.sent and not watched.heard  # expect_speech restarts the stream and does not mark the provider down
