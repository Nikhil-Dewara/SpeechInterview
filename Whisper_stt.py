# import modal

# app = modal.App("voice-interview-whisper")

# # An "Image" is like a recipe for the container Modal will build.
# # We're telling it: install ffmpeg (needed to read audio files)
# # and the openai-whisper Python package.

# # this builds a lightweight Linux environment in the cloud
# image = (
#     modal.Image.debian_slim() #Start with a minimal Linux operating system
#     .apt_install("ffmpeg") #(a tool for reading/converting audio files)
#     .pip_install("openai-whisper")
# )



# @app.cls(image=image, gpu="T4")
# class Whisper:
#     # This runs ONCE when a container starts up, not on every request.
#     # That's how we avoid reloading the model (and wasting GPU seconds) every time.
#     @modal.enter()
#     def load_model(self):
#         import whisper
#         # "base" is a good balance: fast, cheap, and accurate enough for interviews.
#         # (Options from cheapest/fastest to most accurate: tiny, base, small, medium, large)
#         self.model = whisper.load_model("small")

#     # This is the actual function we'll call repeatedly.
#     @modal.method()
#     def transcribe(self, audio_bytes: bytes):
#         import tempfile

#         # Whisper needs an actual audio file on disk, so we write the
#         # bytes we received into a temporary file first.
#         with tempfile.NamedTemporaryFile(suffix=".mp3") as f:
#             f.write(audio_bytes)
#             f.flush()
#             result = self.model.transcribe(f.name)

#         return result["text"]


# # This runs locally on your laptop, reads a test audio file,
# # sends it to the cloud function above, and prints what comes back.
# @app.local_entrypoint()
# def main():
#     with open("test_audio.mp3", "rb") as f:
#         audio_bytes = f.read()

#     text = Whisper().transcribe.remote(audio_bytes)
#     print("Transcribed text:", text)
import modal

app = modal.App("voice-interview-whisper")

# An "Image" is like a recipe for the container Modal will build.
# We're telling it: install ffmpeg (needed to read audio files)
# and the openai-whisper Python package.
image = (
    modal.Image.debian_slim()
    .apt_install("ffmpeg")
    .pip_install("openai-whisper")
)


@app.cls(image=image, gpu="T4", scaledown_window=300)
class Whisper:
    # This runs ONCE when a container starts up, not on every request.
    # That's how we avoid reloading the model (and wasting GPU seconds) every time.
    @modal.enter()
    def load_model(self):
        import whisper
        # "small" is noticeably more accurate than "base", especially for
        # names and accents, while still being fast/cheap on a T4 GPU.
        # (Options from cheapest/fastest to most accurate: tiny, base, small, medium, large)
        self.model = whisper.load_model("small")

    # This is the actual function we'll call repeatedly.
    # 'suffix' lets the caller tell us what audio format this is
    # (.wav from Python scripts, .webm from a browser microphone, etc).
    @modal.method()
    def transcribe(self, audio_bytes: bytes, suffix: str = ".wav"):
        import tempfile

        # Whisper needs an actual audio file on disk, so we write the
        # bytes we received into a temporary file first.
        with tempfile.NamedTemporaryFile(suffix=suffix) as f:
            f.write(audio_bytes)
            f.flush()
            result = self.model.transcribe(f.name)

        return result["text"]


# This runs locally on your laptop, reads a test audio file,
# sends it to the cloud function above, and prints what comes back.
@app.local_entrypoint()
def main():
    with open("test_audio.mp3", "rb") as f:
        audio_bytes = f.read()

    text = Whisper().transcribe.remote(audio_bytes)
    print("Transcribed text:", text)