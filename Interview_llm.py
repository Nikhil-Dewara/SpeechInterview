import modal

app = modal.App("voice-interview-llm")

image = (
    modal.Image.debian_slim()
    .pip_install("transformers", "torch", "accelerate")
)

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# This is the "personality" and rules we give the AI.
# Everything about its interviewing behavior lives in this text.
SYSTEM_PROMPT = """You are an AI interviewer conducting a screening interview
for a software engineering role. Your job each turn is to:

1. Read the candidate's last answer.
2. If the answer is vague, too short, or avoids the question, ask ONE
   short, specific follow-up question to dig deeper.
3. If the answer is clear and complete, move on and ask the next relevant
   interview question.
4. If the candidate explicitly refuses to continue, says they don't want
   to answer, asks to stop/leave, or gives hostile/dismissive responses
   two or more times in a row, END the interview gracefully instead of
   asking another question. Thank them for their time and clearly state
   the interview has ended. Then add the exact marker [INTERVIEW_COMPLETE]
   at the very end of your message, after your closing sentence.
5. Keep your questions short (1-2 sentences). Ask only ONE question at a time.
6. Do not explain your reasoning to the candidate. Just ask the question,
   or end the interview if rule 4 applies.
"""


@app.cls(image=image, gpu="T4", scaledown_window=300, min_containers=1,
          secrets=[modal.Secret.from_name("huggingface-secret")])
class InterviewLLM:
    @modal.enter()
    def load_model(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.float16,
            device_map="cuda",
        )

    @modal.method()
    def next_question(self, conversation_history: list):
        # conversation_history looks like:
        # [{"role": "assistant", "content": "Tell me about yourself"},
        #  {"role": "user", "content": "I'm a backend developer..."}]

        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history

        # This converts our messages list into the exact text format
        # this specific model was trained to expect.
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to("cuda")

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=40,      # was 60 — your prompt already asks for 1-2 short
                                     # sentences, so the extra headroom wasn't needed
            do_sample=False,        # was True with temperature=0.7 — sampling adds
                                     # real overhead per token; greedy decoding is
                                     # faster and plenty consistent for short
                                     # interview follow-up questions
        )

        # The output includes our original prompt text too, so we slice
        # it off and only decode the NEW tokens the model generated.
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        return response.strip()


@app.local_entrypoint()
def main():
    # Simulating one turn of an interview: the AI already asked
    # "Tell me about yourself" and the candidate gave a vague answer.
    history = [
        {"role": "assistant", "content": "Tell me about your backend development experience."},
        {"role": "user", "content": "I've worked with some APIs before."},
    ]

    question = InterviewLLM().next_question.remote(history)
    print("AI's next question:", question)