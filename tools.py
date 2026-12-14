from datetime import datetime
import requests
import json
from Utilities.utility import log
from rag import search
def get_current_time():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def get_city_weather(city):
    url = f"https://wttr.in/{city}?format=3"
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.text

def search_knowledge_base(query):
    results = search(query, top_k=3)
    log(f"Knowledge base search: {query}")
    for r in results:
        log(f"  {r['score']:.2f} - {r['source']} #{r['chunk_id']}")
    blocks = []
    for r in results:
        sourceFilename = r['source']
        chunkId = r['chunk_id']
        chunkText = r['text']

        header = f"[{sourceFilename} #{chunkId}]"
        block = f"{header}\n{chunkText}"
        blocks.append(block)

    return "\n\n".join(blocks)



TOOLS = [
    {
      "type":"function",
      "function": {
        "name": "get_current_time",
        "description": "Returns current date and time as a formatted string.",
        "parameters": {
            "type": "object",
            "properties": {}
        }
    }
    },
    {
        "type":"function",
        "function":{
            "name":"get_city_weather",
            "description":"Returns the current weather for given city.",
        "parameters":{
            "type":"object",
            "properties":{
                "city":{
                    "type":"string",
                    "description":"City to get weather for."
                }
            },
            "required":["city"]
        }
        }
    },
    {
        "type":"function",
        "function":{
            "name":"search_knowledge_base",
            "description":"searches amaz company database: leave, medical, hr, hiring, tech, incident reports and travel expense policies. use it for any q abt company policy. returns most relevant passages with their source",
            "parameters":{
                        "type":"object",
                        "properties":{
                            "query":{
                                "type":"string",
                                "description":"user question rewritten as short self contained search query"
                            }
                        },
                        "required":["query"]
                    }
        },
    }
]

FUNCTION_NAME_TO_FUNCTION_MAP = {
    "get_current_time":get_current_time,
    "get_city_weather":get_city_weather,
    "search_knowledge_base":search_knowledge_base
}

def run_tool(tool_call):
    func_name = tool_call.function.name
    func_args = {}

    try:
        func_args = json.loads(tool_call.function.arguments or "{}")
        log(f"⚙️ {func_name}({func_args})")
        fn = FUNCTION_NAME_TO_FUNCTION_MAP[func_name]
        result = fn(**func_args)
    except Exception as e:
        result = f"Error while running {func_name}: {e}"
    log(f"➡️ {result}")
    return result