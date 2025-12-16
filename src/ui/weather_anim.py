def icon_for(state: str) -> str:
    return {
        "Sunny": "☀️",
        "Cloudy": "☁️",
        "Rainy": "🌧️",
        "Stormy": "⛈️",
    }.get(state, "❓")