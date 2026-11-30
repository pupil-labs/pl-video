from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from queue import LifoQueue
from typing import NamedTuple

from pupil_labs.video_reader._decoder import ALL_THREADS, FEW_THREADS, Decoder
from pupil_labs.video_reader.frame import VideoFrame


class Job(NamedTuple):
    keyframe: int
    targets: list[int]


WORKERS = 4


def frames_in_order(
    decoder: Decoder,
    open_decoder: Callable[[int], Decoder],
    jobs: Iterator[Job],
) -> Iterator[VideoFrame]:
    upcoming = next(jobs, None)
    if upcoming is None:
        return
    start, stop = decoder.group_of(upcoming.keyframe)
    group_length = stop - start
    big_frames = decoder.big_frames
    # Two keyframe groups of big frames take too much memory.
    budget = (1 if big_frames else 2) * group_length
    idle: dict[int, LifoQueue[Decoder]] = {
        ALL_THREADS: LifoQueue(),
        FEW_THREADS: LifoQueue(),
    }

    def collect(
        threads: int, keyframe: int, targets: list[int]
    ) -> dict[int, VideoFrame]:
        decoders = idle[threads]
        worker = open_decoder(threads) if decoders.empty() else decoders.get()
        try:
            return worker.collect(keyframe, targets)
        finally:
            decoders.put(worker)

    pending: deque[tuple[Job, Future[dict[int, VideoFrame]] | None]] = deque()
    previous: int | None = None
    in_flight = 0

    def submit_what_fits() -> None:
        nonlocal upcoming, previous, in_flight
        while upcoming is not None and (
            not pending
            or (len(pending) < WORKERS and in_flight + len(upcoming.targets) <= budget)
        ):
            keyframe, targets = upcoming
            dense = 2 * len(targets) >= group_length
            stepping_back = previous is not None and keyframe < previous
            in_caller = previous is None or (dense and big_frames and stepping_back)
            if in_caller:
                future = None
            else:
                threads = ALL_THREADS if dense and big_frames else FEW_THREADS
                future = pool.submit(collect, threads, keyframe, targets)
            pending.append((upcoming, future))
            previous = keyframe
            in_flight += len(targets)
            upcoming = next(jobs, None)

    with ThreadPoolExecutor(WORKERS) as pool:
        try:
            submit_what_fits()
            while pending:
                (keyframe, targets), future = pending.popleft()
                in_flight -= len(targets)
                if future is None:
                    submit_what_fits()
                    frames = decoder.collect(keyframe, targets)
                else:
                    frames = future.result()
                    submit_what_fits()
                yield from _hand_out(frames, targets)
        finally:
            pool.shutdown(cancel_futures=True)
            for decoders in idle.values():
                while not decoders.empty():
                    decoders.get().close()


def _hand_out(
    frames: dict[int, VideoFrame], targets: list[int]
) -> Iterator[VideoFrame]:
    last = {index: position for position, index in enumerate(targets)}
    for position, index in enumerate(targets):
        yield frames.pop(index) if last[index] == position else frames[index]
