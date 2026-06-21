"""
============================================================
 TRAVEL AGENT with Phi-4-mini + Function Calling
 (GitHub Models version — no GPU, no download needed)
============================================================

 WHAT THIS DOES (Simple explanation):
 ─────────────────────────────────────
 You type: "Book me a trip from London to New York"

 Phi-4-mini thinks: "I need 2 tools for this"
   → calls booking_flight() → gets flight options
   → calls booking_hotel() → gets hotel options

 Phi reads all results → writes a friendly travel summary

 BASED ON:
 PhiCookBook/md/02.Application/07.FunctionCalling/Phi4/Multiagents/
 Adapted to use GitHub Models API (no local GPU required)
============================================================
"""

import os, sys, json, re
from openai import OpenAI
from dotenv import load_dotenv

# ── Load your GitHub Models credentials from .env ────────────────────────────
load_dotenv(".env")
client = OpenAI(
    base_url=os.getenv("AZURE_AI_ENDPOINT", "https://models.inference.ai.azure.com"),
    api_key=os.getenv("AZURE_AI_KEY"),
)
MODEL = os.getenv("PHI_MODEL_NAME", "Phi-4-mini-instruct")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Define the TOOLS (what abilities the agent has)
# ─────────────────────────────────────────────────────────────────────────────
# Think of tools like phone numbers Phi can call.
# Phi reads the description and decides WHEN to call each one.

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "booking_flight",
            "description": "Search and book flight tickets between two airports",
            "parameters": {
                "type": "object",
                "properties": {
                    "departure": {
                        "type": "string",
                        "description": "Departure airport code (e.g. LHR for London Heathrow)"
                    },
                    "destination": {
                        "type": "string",
                        "description": "Destination airport code (e.g. JFK for New York)"
                    },
                    "outbound_date": {
                        "type": "string",
                        "description": "Outbound flight date in YYYY-MM-DD format"
                    },
                    "return_date": {
                        "type": "string",
                        "description": "Return flight date in YYYY-MM-DD format"
                    }
                },
                "required": ["departure", "destination", "outbound_date", "return_date"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "booking_hotel",
            "description": "Search and book hotel rooms in a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name where hotel is needed (e.g. New York)"
                    },
                    "check_in_date": {
                        "type": "string",
                        "description": "Check-in date in YYYY-MM-DD format"
                    },
                    "check_out_date": {
                        "type": "string",
                        "description": "Check-out date in YYYY-MM-DD format"
                    }
                },
                "required": ["city", "check_in_date", "check_out_date"]
            }
        }
    }
]

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Implement the TOOL FUNCTIONS (mock data — swap with SerpAPI if you have a key)
# ─────────────────────────────────────────────────────────────────────────────
# These are the actual functions that run when Phi decides to call a tool.
# Currently returns realistic mock data so you can test without any API key.
# To use REAL data: sign up at serpapi.com → paste your key below.

SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")  # Optional: add SERPAPI_KEY=xxx to your .env

def booking_flight(departure: str, destination: str, outbound_date: str, return_date: str) -> dict:
    """Search for flights. Uses SerpAPI if key available, otherwise returns mock data."""

    if SERPAPI_KEY:
        # ── Real SerpAPI call ──────────────────────────────────────────────
        import requests
        go = requests.get("https://serpapi.com/search", params={
            "engine": "google_flights",
            "departure_id": departure,
            "arrival_id": destination,
            "outbound_date": outbound_date,
            "return_date": return_date,
            "currency": "USD",
            "hl": "en",
            "api_key": SERPAPI_KEY
        })
        if go.status_code == 200:
            return go.json()
        return {"error": f"API error {go.status_code}"}

    # ── Mock data (realistic sample) ──────────────────────────────────────
    print(f"   [TOOL] booking_flight({departure} → {destination}, {outbound_date} to {return_date})")
    return {
        "outbound_flights": [
            {"airline": "British Airways", "flight": "BA117", "departure": f"{departure} 09:00", "arrival": f"{destination} 12:00", "duration": "7h 00m", "price_usd": 420, "class": "Economy"},
            {"airline": "Virgin Atlantic",  "flight": "VS003", "departure": f"{departure} 14:30", "arrival": f"{destination} 17:45", "duration": "7h 15m", "price_usd": 385, "class": "Economy"},
            {"airline": "Delta Air Lines",  "flight": "DL401", "departure": f"{departure} 18:00", "arrival": f"{destination} 21:10", "duration": "7h 10m", "price_usd": 349, "class": "Economy"},
        ],
        "return_flights": [
            {"airline": "American Airlines", "flight": "AA100", "departure": f"{destination} 22:00", "arrival": f"{departure}+1 10:25", "duration": "7h 25m", "price_usd": 390, "class": "Economy"},
            {"airline": "British Airways",   "flight": "BA178", "departure": f"{destination} 19:15", "arrival": f"{departure}+1 07:30", "duration": "7h 15m", "price_usd": 410, "class": "Economy"},
        ]
    }

def booking_hotel(city: str, check_in_date: str, check_out_date: str) -> dict:
    """Search for hotels. Uses SerpAPI if key available, otherwise returns mock data."""

    if SERPAPI_KEY:
        # ── Real SerpAPI call ──────────────────────────────────────────────
        import requests
        resp = requests.get("https://serpapi.com/search", params={
            "engine": "google_hotels",
            "q": city,
            "check_in_date": check_in_date,
            "check_out_date": check_out_date,
            "adults": "1",
            "currency": "USD",
            "gl": "us",
            "hl": "en",
            "api_key": SERPAPI_KEY
        })
        if resp.status_code == 200:
            return resp.json().get("properties", [])
        return {"error": f"API error {resp.status_code}"}

    # ── Mock data (realistic sample) ──────────────────────────────────────
    print(f"   [TOOL] booking_hotel({city}, {check_in_date} to {check_out_date})")
    return {
        "hotels": [
            {"name": "The Park Hyatt New York",         "stars": 5, "rating": 4.9, "address": "153 W 57th St", "price_per_night_usd": 398, "amenities": ["Spa", "Pool", "Restaurant", "Free Wi-Fi"]},
            {"name": "The Fifty Sonesta Hotel",         "stars": 4, "rating": 4.1, "address": "155 E 50th St", "price_per_night_usd": 236, "amenities": ["Bar", "Gym", "Free wine hours", "Free Wi-Fi"]},
            {"name": "The Manhattan Times Square",      "stars": 4, "rating": 3.8, "address": "790 7th Ave",   "price_per_night_usd": 218, "amenities": ["Restaurant", "Gym", "Business center"]},
            {"name": "Marriott Marquis Times Square",   "stars": 4, "rating": 4.2, "address": "1535 Broadway", "price_per_night_usd": 289, "amenities": ["Rooftop bar", "Spa", "Pool", "Restaurant"]},
            {"name": "The Langham New York",            "stars": 5, "rating": 4.8, "address": "400 5th Ave",   "price_per_night_usd": 450, "amenities": ["Spa", "Michelin restaurant", "Pool", "Concierge"]},
        ]
    }

# Map function names (strings) to actual Python functions
TOOL_FUNCTIONS = {
    "booking_flight": booking_flight,
    "booking_hotel":  booking_hotel,
}

# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: The AGENT LOOP — 3 phases
# ─────────────────────────────────────────────────────────────────────────────
#
#  Phase 1: Ask Phi → Phi decides which tools to call
#  Phase 2: Execute those tools → collect results
#  Phase 3: Send results back to Phi → Phi writes final answer

def run_travel_agent(user_request: str):
    print("\n" + "="*60)
    print(" TRAVEL AGENT — Powered by Phi-4-mini")
    print("="*60)
    print(f"\n You asked: {user_request}\n")

    # ── PHASE 1: Send request to Phi ────────────────────────────────────────
    # We include the tools list so Phi knows what it can call.
    print("─"*60)
    print(" PHASE 1: Phi is thinking about which tools to call...")
    print("─"*60)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a professional travel agent. When the user asks about booking "
                "travel, use the available tools to search for flights and hotels. "
                "Always call both booking_flight and booking_hotel when a trip is requested. "
                "Use real airport codes (e.g. LHR for London, JFK for New York)."
            )
        },
        {
            "role": "user",
            "content": user_request
        }
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",  # Let Phi decide when to use tools
        max_tokens=1024,
    )

    assistant_message = response.choices[0].message
    raw_text = assistant_message.content or ""

    # ── Parse tool calls: try OpenAI format first, then fallback to JSON text ─
    # Phi-4-mini via API sometimes returns tool calls as plain JSON text
    # rather than the structured tool_calls field. We handle both cases.
    parsed_tool_calls = []

    if assistant_message.tool_calls:
        # Standard OpenAI function calling format
        for tc in assistant_message.tool_calls:
            parsed_tool_calls.append({
                "id":   tc.id,
                "name": tc.function.name,
                "args": json.loads(tc.function.arguments)
            })
    else:
        # Fallback: parse JSON array from the text response
        json_match = re.search(r'\[\s*\{.*?\}\s*\]', raw_text, re.DOTALL)
        if json_match:
            try:
                calls = json.loads(json_match.group())
                for i, call in enumerate(calls):
                    if "name" in call and call["name"] in TOOL_FUNCTIONS:
                        parsed_tool_calls.append({
                            "id":   f"call_{i}",
                            "name": call["name"],
                            "args": call.get("arguments", call.get("parameters", {}))
                        })
            except json.JSONDecodeError:
                pass

    if not parsed_tool_calls:
        print("\n Phi responded directly (no tools needed):")
        print(raw_text)
        return

    print(f"\n Phi decided to call {len(parsed_tool_calls)} tool(s):")
    for tc in parsed_tool_calls:
        print(f"  → {tc['name']}({', '.join(f'{k}={v}' for k,v in tc['args'].items())})")

    # ── PHASE 2: Execute the tools ───────────────────────────────────────────
    print("\n" + "─"*60)
    print(" PHASE 2: Executing tools (calling real APIs / mock data)...")
    print("─"*60)

    # Add Phi's message to history + tool results
    messages.append({"role": "assistant", "content": raw_text})

    # Execute each tool Phi requested
    tool_results_summary = {}
    for tc in parsed_tool_calls:
        tool_result = TOOL_FUNCTIONS[tc["name"]](**tc["args"])
        tool_results_summary[tc["name"]] = tool_result
        messages.append({
            "role": "user",
            "content": f"[Tool result for {tc['name']}]: {json.dumps(tool_result, indent=2)}"
        })

    print("\n   Tools executed. Sending results back to Phi...")

    # ── PHASE 3: Phi reads results and writes final answer ───────────────────
    print("\n" + "─"*60)
    print(" PHASE 3: Phi is reading results and writing your travel plan...")
    print("─"*60)

    messages.append({
        "role": "user",
        "content": (
            "Based on the tool results above, please write a clear and friendly travel plan summary. "
            "Include the best flight options with prices, airlines, and times. "
            "Include the best hotel options with star ratings, prices per night, and amenities. "
            "Format it nicely so it's easy to read."
        )
    })

    final_response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=2048,
    )

    final_answer = final_response.choices[0].message.content

    print("\n" + "="*60)
    print(" TRAVEL PLAN FROM PHI")
    print("="*60)
    print(final_answer)
    print("="*60)

    return final_answer


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Run it!
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # You can change this to any travel request you like
    USER_REQUEST = (
        "I have a business trip from London to New York "
        "from March 21 2025 to March 27 2025. "
        "Can you help me book a hotel and flight tickets?"
    )

    # Try a custom request from command line too:
    # python 06_travel_agent.py "Book me a trip from Mumbai to Dubai next weekend"
    if len(sys.argv) > 1:
        USER_REQUEST = " ".join(sys.argv[1:])

    run_travel_agent(USER_REQUEST)
