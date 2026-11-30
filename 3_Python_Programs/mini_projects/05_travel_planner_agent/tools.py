"""
The travel agent's tools: normal Python functions. The model never runs them; it ASKS, and the app runs them.
Weather and distances use the free Open-Meteo API (no key). Budgets and attractions are small local tables,
so the app stays free - in a real product they would call booking or maps APIs.
"""
import math
import requests

# Rough daily cost per person in rupees: (budget, comfort) - edit freely
CITY_COSTS = {"goa": (3500, 9000), "jaipur": (3000, 8000), "manali": (3200, 8500), "mumbai": (4500, 12000),
              "hyderabad": (3000, 8000), "kochi": (3000, 7500), "delhi": (3800, 10000), "varanasi": (2500, 6500)}
ATTRACTIONS = {
    "goa": ["Baga and Anjuna beaches", "Old Goa churches (UNESCO)", "Dudhsagar waterfalls", "Fontainhas Latin quarter"],
    "jaipur": ["Amber Fort", "Hawa Mahal", "City Palace", "Nahargarh Fort at sunset"],
    "manali": ["Solang Valley", "Hadimba Temple", "Old Manali cafes", "Rohtang Pass (permit needed)"],
    "mumbai": ["Gateway of India", "Marine Drive", "Elephanta Caves", "Colaba street food"],
    "hyderabad": ["Charminar and Laad Bazaar", "Golconda Fort", "Salar Jung Museum", "Biryani crawl"],
    "kochi": ["Fort Kochi and Chinese fishing nets", "Mattancherry Palace", "Kathakali show", "Backwater day trip"],
    "delhi": ["Red Fort", "Qutub Minar", "Humayun's Tomb", "Chandni Chowk food walk"],
    "varanasi": ["Ganga aarti at Dashashwamedh Ghat", "Sunrise boat ride", "Sarnath", "Kashi Vishwanath corridor"],
}


def _geocode(city):
    r = requests.get("https://geocoding-api.open-meteo.com/v1/search", params={"name": city, "count": 1}, timeout=10).json()
    if not r.get("results"):
        raise ValueError(f"City '{city}' not found. Check the spelling.")
    return r["results"][0]["latitude"], r["results"][0]["longitude"]


def weather_forecast(city: str, days: int = 3) -> dict:
    """Daily max/min temperature and rain chance for the next few days."""
    lat, lon = _geocode(city)
    d = requests.get("https://api.open-meteo.com/v1/forecast", timeout=10, params={
        "latitude": lat, "longitude": lon, "forecast_days": max(1, min(int(days), 7)), "timezone": "auto",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max"}).json()["daily"]
    return {"city": city, "days": [{"date": t, "max_c": hi, "min_c": lo, "rain_chance_pct": rain} for t, hi, lo, rain
                                   in zip(d["time"], d["temperature_2m_max"], d["temperature_2m_min"],
                                          d["precipitation_probability_max"])]}


def distance_km(from_city: str, to_city: str) -> dict:
    """Straight-line distance between two cities, plus a rough travel-time hint."""
    (lat1, lon1), (lat2, lon2) = _geocode(from_city), _geocode(to_city)
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    km = round(6371 * 2 * math.asin(math.sqrt(a)))                      # the haversine formula
    hint = "a short drive or train" if km < 300 else "an overnight train or a short flight" if km < 900 else "a flight"
    return {"from": from_city, "to": to_city, "km": km, "suggestion": hint}


def estimate_budget(city: str, days: int, travellers: int = 1, style: str = "budget") -> dict:
    """Estimated stay + food + local travel cost in rupees (excluding getting there)."""
    costs = CITY_COSTS.get(city.lower().strip())
    if not costs:
        raise ValueError(f"No cost data for '{city}'. Known cities: {', '.join(CITY_COSTS)}.")
    per_day = costs[1] if style.lower().startswith("comfort") else costs[0]
    return {"city": city, "style": style, "per_person_per_day": per_day,
            "total_rupees": per_day * int(days) * int(travellers)}


def top_attractions(city: str) -> dict:
    """A few must-see places in a city."""
    places = ATTRACTIONS.get(city.lower().strip())
    if not places:
        raise ValueError(f"No attraction list for '{city}'. Known cities: {', '.join(ATTRACTIONS)}.")
    return {"city": city, "attractions": places}


IMPL = {"weather_forecast": weather_forecast, "distance_km": distance_km,
        "estimate_budget": estimate_budget, "top_attractions": top_attractions}

# What the model sees: name + description + JSON schema. Descriptions are prompts - be specific (Session 17).
SCHEMAS = [
    {"name": "weather_forecast", "description": "Daily weather forecast (max/min °C, rain chance) for a city, up to 7 days ahead.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}},
    {"name": "distance_km", "description": "Distance in km between two cities and how to travel between them.",
     "parameters": {"type": "object", "properties": {"from_city": {"type": "string"}, "to_city": {"type": "string"}},
                    "required": ["from_city", "to_city"]}},
    {"name": "estimate_budget", "description": "Estimated cost in rupees for stay, food and local travel. "
                                               "style is 'budget' or 'comfort'. Use it for ANY cost question.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                                                     "travellers": {"type": "integer"}, "style": {"type": "string"}},
                    "required": ["city", "days"]}},
    {"name": "top_attractions", "description": "A few must-see places in a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
]
