import modal

app = modal.App("voice-interview-tts")

image = modal.Image.debian_slim().pip_install("transformers", "torch", "scipy")

MODEL_NAME = "facebook/mms-tts-eng"


@app.cls(image=image, gpu="T4", secrets=[modal.Secret.from_name("huggingface-secret")],
          scaledown_window=300, min_containers=1)
class TTS:
    @modal.enter()
    def load_model(self):
        from transformers import VitsModel, AutoTokenizer
        self.model = VitsModel.from_pretrained(MODEL_NAME)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    @modal.method()
    def speak(self, text: str):
        import torch
        import scipy.io.wavfile
        import io

        # Same idea as before: text -> numbers the model understands
        inputs = self.tokenizer(text, return_tensors="pt")

        # Run the model. "waveform" is the raw sound wave the model generated,
        # as a big list of numbers representing air pressure over time.
        with torch.no_grad():
            output = self.model(**inputs).waveform

        # We need to package that raw waveform into an actual playable
        # .wav audio file (in memory, not saved to disk yet).
        buffer = io.BytesIO()
        scipy.io.wavfile.write(
            buffer,
            rate=self.model.config.sampling_rate,
            data=output.float().numpy().T,
        )
        return buffer.getvalue()


@app.local_entrypoint()
def main():
    question = "Can you describe a project where you had to optimize performance?"

    audio_bytes = TTS().speak.remote(question)

    # Save the returned audio bytes as an actual .wav file on your laptop
    # so you can double-click and listen to it.
    with open("output_question.wav", "wb") as f:
        f.write(audio_bytes)

    print("Saved audio to output_question.wav — play it to hear the AI's voice!")