# Tests

- `pytest` runs the unit tests: text clean-up, loudness and the Wyoming conversation, without a model.
- `tests/speech_test.sh IMAGE` starts a built image on the CPU, has it speak and checks the words with Whisper.

`voice.ogg` is LibriSpeech utterance 5703-47212-0000 (V. Panayotov et al.,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), as distributed with librosa.
