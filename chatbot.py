import ollama

history = []

while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    history.append({"role": "user", "content": user_input})

    print("Bot: ", end="", flush=True)
    full_reply = ""

    stream = ollama.chat(model="llama3.2", messages=history, stream=True)
    for chunk in stream:
        piece = chunk["message"]["content"]
        print(piece, end="", flush=True)
        full_reply += piece

    history.append({"role": "assistant", "content": full_reply})