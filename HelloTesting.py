import modal

app= modal.App("voice-interview-hello")

@app.function()
def say_hello(name:str):
    return f"Hello {name}, this function ran on modal's cloud not you laptop"

@app.local_entrypoint()
def main():
    result=say_hello.remote("Nik")
    print(result)