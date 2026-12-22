import json
from openai import OpenAI

# Connects to your running ollama/ollama Docker container
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

# Load name -> system prompt mapping from personas.json
with open("personas.json", "r", encoding="utf-8") as f:
    raw_personas = json.load(f)

PERSONAS = {
    item["name"].strip().lower(): (item["name"].strip(), item["system"])
    for item in raw_personas
}

def pick_persona():
    names = ", ".join(display for display, _ in PERSONAS.values())
    print(f"\nAvailable personas: {names}")
    while True:
        choice = input("Enter persona name: ").strip().lower()
        if choice in PERSONAS:
            return PERSONAS[choice]
        print("Invalid name. Try again.")

active_name, system_prompt = pick_persona()
messages = [{"role": "system", "content": system_prompt}]

print(f"\nChatting with {active_name}! (Type 'switch' to change persona, 'exit' to quit)\n")

while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue
    if user_input.lower() == "exit":
        break
    if user_input.lower() == "switch":
        active_name, system_prompt = pick_persona()
        messages = [{"role": "system", "content": system_prompt}]
        print(f"\nSwitched to {active_name}!\n")
        continue

    messages.append({"role": "user", "content": user_input})
    
    # Stream response tokens word-by-word
    stream = client.chat.completions.create(
        model="nityaa",
        messages=messages,
        temperature=0.85,
        stream=True,
        extra_body={"min_p": 0.05, "repeat_penalty": 1.12}
    )

    print(f"\n{active_name}: ", end="", flush=True)
    full_reply = []
    for chunk in stream:
        token = chunk.choices[0].delta.content
        if token:
            print(token, end="", flush=True)
            full_reply.append(token)
    print("\n")

    messages.append({"role": "assistant", "content": "".join(full_reply)})
