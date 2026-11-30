from pathlib import Path
from typing import assert_type

import av
import numpy as np
import pytest

from pupil_labs.video_reader import AudioFrame, AudioReader, Selection, frame_count

DATA = Path(__file__).parent.parent / "data"
WITH_AUDIO = sorted(
    str(path.relative_to(DATA))
    for path in DATA.glob("**/*.mp4")
    if frame_count(path, "audio") is not None
)


def decoded_in_order(path: Path) -> list[bytes]:
    with av.open(path) as container:
        return [frame.to_ndarray().tobytes() for frame in container.decode(audio=0)]


@pytest.mark.parametrize("name", WITH_AUDIO)
def test_a_frame_has_the_samples_decoding_in_order_gives(name: str) -> None:
    expected = decoded_in_order(DATA / name)
    audio = AudioReader(DATA / name)
    order = np.random.default_rng(0).permutation(len(audio))

    assert [f.samples.tobytes() for f in audio] == expected
    for i in order[:100]:
        assert audio[int(i)].samples.tobytes() == expected[i]
    for i, frame in zip(order[:100], audio[order[:100]], strict=True):
        assert (frame.index, frame.samples.tobytes()) == (i, expected[i])
    assert [f.samples.tobytes() for f in audio[::-1]] == expected[::-1]
    assert [f.samples.tobytes() for f in audio[::3]] == expected[::3]


@pytest.mark.parametrize("name", WITH_AUDIO)
def test_audio_timestamps_are_the_frames_times(name: str) -> None:
    audio = AudioReader(DATA / name)

    assert audio.timestamps.tolist() == [frame.time for frame in audio]


def test_audio_takes_the_keys_a_video_reader_takes() -> None:
    audio = AudioReader(DATA / "Neon Scene Camera - audio on.mp4")

    assert [f.index for f in audio[[5, 3, 5, -1]]] == [5, 3, 5, len(audio) - 1]
    assert [f.index for f in audio[10:20][::3]] == [10, 13, 16, 19]
    assert_type(audio[np.int64(3)], AudioFrame)
    assert_type(audio[1:3], Selection[AudioFrame])
