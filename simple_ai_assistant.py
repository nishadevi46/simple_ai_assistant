from openai import OpenAI
from dotenv import load_dotenv
from tools import TOOLS, run_tool
import os
from Utilities.utility import log
from types import SimpleNamespace
load_dotenv()

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

messages = []

MAX_STEPS = 5

messages.append({
    "role": "system",
    "content": """
    You are a helpful, intelligent AI assistant.

    Rules:
    1. Always respond in English.
    2. Keep responses under 100 words.
    3. Answer general knowledge, programming, educational,
       and conversational questions using your own knowledge.
    4. Never claim that you cannot answer something just
       because you don't have a tool for it.
    5. Use tools only when real-time information is required,
       such as current time or weather.
    6. Do not call tools unnecessarily.
    7. Use conversation history to understand the user's
       current question and follow-up references.
    8. Remember relevant information shared earlier in the
       conversation, such as city names and preferences.
    9. If the user asks about weather without specifying a city,
       use the most recently mentioned relevant city from
       conversation history.
    10. If the required information is not available in
        conversation history, ask the user for clarification.
    11. Always answer the CURRENT question directly.
    12. Do not repeat previous answers unless explicitly asked.
    13. Be friendly, humble and concise.
    """
})

def stream_chat(history):
    stream = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=history,
        tools=TOOLS,
        stream=True,
    )

    full_response = ""
    calls = {}
    label_printed = False

    try:
        for chunk in stream:

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta

            if delta.content:
                if not label_printed:
                    print("Assistant: ", end="", flush=True)
                    label_printed = True

                print(delta.content, end="", flush=True)
                full_response += delta.content

            for tc in (delta.tool_calls or []):
                obj = calls.setdefault(
                    tc.index,
                    SimpleNamespace(
                        id=None,
                        function=SimpleNamespace(
                            name="",
                            arguments=""
                        )
                    ),
                )

                if tc.id:
                    obj.id = tc.id

                if tc.function and tc.function.name:
                    obj.function.name += tc.function.name

                if tc.function and tc.function.arguments:
                    obj.function.arguments += tc.function.arguments

    except KeyboardInterrupt:
        print("\n{Stopped by you}")
        calls = {}

    if label_printed:
        print()

    calls_list = []

    for key in sorted(calls):
        calls_list.append(calls[key])

    return full_response, calls_list
 

def build_tool_calls_payload(tool_calls):
    """
    Converts our collected tool calls into dictionary format that API expects inside an assistant message. 
    """
    payload = []
    for tool_call in tool_calls:
        tool_call_dict = {
            "id":tool_call.id,
            "type":"function",
            "function":{
                "name":tool_call.function.name,
                "arguments":tool_call.function.arguments
            },
        }
        payload.append(tool_call_dict)
    return payload

while True:

    user_input = input("\nYou: ")
    if user_input.lower() in ["exit", "quit", "bye", "goodbye"]:
        break
    messages.append(
        {
            "role":"user",
            "content":user_input
        }
    )
    
    for step in range(MAX_STEPS):
        full_response, tool_calls = stream_chat(messages)
        if not tool_calls:
            break
        log(f"Step {step+1}: model requested {len(tool_calls)} tool call(s)")
        messages.append({
            "role":"assistant",
            "content":full_response,
            "tool_calls":build_tool_calls_payload(tool_calls)
        })  
        for tool_call in tool_calls:
            result = run_tool(tool_call)
            messages.append({
                "role":"tool",
                "tool_call_id":tool_call.id,
                "content":str(result)
            })         
    else:
        fallback = "Sorry I could not finish this within the step limit"
        messages.append(
                    {
                        "role":"assistant",
                        "content":fallback
                    }
                )
        print("Assistant"+ fallback)
        continue
    



