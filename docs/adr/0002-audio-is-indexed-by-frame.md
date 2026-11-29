# Audio is indexed by frame

`pupil_labs.video_reader.AudioReader` is indexed like `VideoReader`, by audio frame: `audio[i]` is one `AudioFrame` with its `index`, `time`, `pts` and `samples` (float32, channels × samples, 1024 per AAC frame), and a slice, mask or index array returns a lazy `Selection` of frames. `audio.timestamps` holds each frame's time. The reader returns samples as the decoder gives them: it doesn't resample, mix channels or fill gaps.

Neon's audio frames are not evenly spaced. A frame lasts 23 ms, but now and then one starts later: 69 ms after the previous one in a 75-minute recording, 199 ms after it in a 3-minute one. Neon X lines the samples up with the recording by fitting each run of frames to their times, and a frame keeps its own time for that.

## Considered Options

- **Indexed by sample** (`audio[i:j]` returns samples): reads naturally for audio, but it hides the pts jumps behind one sample count, and mapping samples to frames needs every frame to be equally long.
- **Read by time span** (`audio.read(t0, t1)` returns samples on a grid, gaps filled): what Neon X's audio stream asks for, but the grid's time comes from the recording, its parts and its `.time` files, which pl-neon-recording and Neon X own.
- **A waveform summary in the reader** (`audio.peaks(n)`): a drawing concern, and its cache belongs to the app that draws it.

## Consequences

- AAC frames overlap, so a frame decoded right after a seek differs from the same frame read in order. The reader decodes the frame before it first, on a new decoder: a flushed one keeps state that changes frame 0.
- A caller that wants a span of samples concatenates the frames' `samples` and times them from their `time`.
