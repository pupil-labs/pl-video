from pathlib import Path
from typing import assert_type

import av
import numpy as np
import pytest

from pupil_labs.video_reader import AudioFrame, AudioReader, Selection, frame_count
from tests.conftest import TEST_DATA_PATH

DATA = TEST_DATA_PATH
WITH_AUDIO = sorted(
    str(path.relative_to(DATA))
    for path in DATA.glob("**/*.mp4")
    if frame_count(path, "audio") is not None
)


ENCODED = ["primed.mp4", "primed.mkv", "vorbis.mkv", "cut_mid_frame.mp4"]


@pytest.fixture(scope="module")
def encoded(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("aac")
    for name, codec, layout, options in [
        ("primed.mp4", "aac", "mono", {"aac_pns": "0"}),
        ("primed.mkv", "aac", "mono", {"aac_pns": "0"}),
        ("vorbis.mkv", "vorbis", "stereo", {"strict": "experimental"}),
    ]:
        rng = np.random.default_rng(0)
        with av.open(folder / name, "w") as out:
            stream = out.add_stream(codec, rate=44100, layout=layout, options=options)
            assert isinstance(stream, av.AudioStream)
            channels = 2 if layout == "stereo" else 1
            for i in range(40):
                noise = rng.standard_normal((channels, 1024)).astype(np.float32) / 10
                frame = av.AudioFrame.from_ndarray(noise, "fltp", layout)
                frame.rate, frame.pts = 44100, i * 1024
                out.mux(stream.encode(frame))
            out.mux(stream.encode())
    with (
        av.open(folder / "primed.mp4") as primed,
        av.open(folder / "cut_mid_frame.mp4", "w") as out,
    ):
        stream = out.add_stream_from_template(primed.streams.audio[0])
        for packet in primed.demux(audio=0):
            if packet.pts is not None and packet.pts >= 5 * 1024:
                packet.pts = packet.dts = packet.pts - 5 * 1024 - 400
                packet.stream = stream
                out.mux(packet)
    return folder


@pytest.fixture(params=[*WITH_AUDIO, *ENCODED])
def audio_path(request: pytest.FixtureRequest, encoded: Path) -> Path:
    name: str = request.param
    return (encoded if name in ENCODED else DATA) / name


def decoded_in_order(path: Path) -> list[bytes]:
    with av.open(path) as container:
        return [frame.to_ndarray().tobytes() for frame in container.decode(audio=0)]


def test_a_frame_has_the_samples_decoding_in_order_gives(audio_path: Path) -> None:
    expected = decoded_in_order(audio_path)
    audio = AudioReader(audio_path)
    order = np.random.default_rng(0).permutation(len(audio))

    assert [f.samples.tobytes() for f in audio] == expected
    for i in order[:100]:
        assert audio[int(i)].samples.tobytes() == expected[i]
    for i, frame in zip(order[:100], audio[order[:100]], strict=True):
        assert (frame.index, frame.samples.tobytes()) == (i, expected[i])
    assert [f.samples.tobytes() for f in audio[::-1]] == expected[::-1]
    assert [f.samples.tobytes() for f in audio[::3]] == expected[::3]


def test_audio_timestamps_are_the_frames_times(audio_path: Path) -> None:
    audio = AudioReader(audio_path)
    with av.open(audio_path) as container:
        decoded = [frame.time for frame in container.decode(audio=0)]

    assert audio.timestamps.tolist() == [frame.time for frame in audio] == decoded


def test_audio_takes_the_keys_a_video_reader_takes() -> None:
    audio = AudioReader(DATA / "Neon Scene Camera - audio on.mp4")

    assert [f.index for f in audio[[5, 3, 5, -1]]] == [5, 3, 5, len(audio) - 1]
    assert [f.index for f in audio[10:20][::3]] == [10, 13, 16, 19]
    assert_type(audio[np.int64(3)], AudioFrame)
    assert_type(audio[1:3], Selection[AudioFrame])


def test_a_frame_a_codec_delay_trims_starts_with_its_samples(tmp_path: Path) -> None:
    path = tmp_path / "late.webm"
    with av.open(path, "w") as out:
        stream = out.add_stream("libopus", rate=48000, layout="mono")
        assert isinstance(stream, av.AudioStream)
        for i in range(20):
            frame = av.AudioFrame.from_ndarray(np.zeros((1, 960), np.float32), "flt")
            frame.rate, frame.pts = 48000, 48 + i * 960
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    with av.open(path) as container:
        decoded = [frame.time for frame in container.decode(audio=0)]

    audio = AudioReader(path)

    assert audio.timestamps.tolist() == [frame.time for frame in audio] == decoded
