"""Mock weather lookup tool for local testing and multi-session demos."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from mini_agent.tools.base import BaseTool, ToolContext

_CITY_ALIASES: dict[str, str] = {
    "北京": "北京",
    "beijing": "北京",
    "上海": "上海",
    "shanghai": "上海",
    "广州": "广州",
    "guangzhou": "广州",
    "厦门": "厦门",
    "xiamen": "厦门",
    "深圳": "深圳",
    "shenzhen": "深圳",
    "杭州": "杭州",
    "hangzhou": "杭州",
    "成都": "成都",
    "chengdu": "成都",
    "tokyo": "Tokyo",
    "东京": "Tokyo",
    "san francisco": "San Francisco",
    "旧金山": "San Francisco",
}

_WEATHER_DATA: dict[str, dict[str, dict[str, Any]]] = {
    "北京": {
        "today": {"condition": "晴", "temp_c": "2°C ~ 10°C", "advice": "早晚偏冷，注意保暖防风。"},
        "tomorrow": {"condition": "多云", "temp_c": "1°C ~ 9°C", "advice": "适合户外短途活动，建议穿外套。"},
    },
    "上海": {
        "today": {"condition": "小雨", "temp_c": "9°C ~ 14°C", "advice": "出门请带伞，路面湿滑注意安全。"},
        "tomorrow": {"condition": "阴转晴", "temp_c": "8°C ~ 15°C", "advice": "午后转晴，早晚温差略大。"},
    },
    "广州": {
        "today": {"condition": "多云", "temp_c": "16°C ~ 23°C", "advice": "体感舒适，适合通勤与外出。"},
        "tomorrow": {"condition": "阵雨", "temp_c": "15°C ~ 21°C", "advice": "建议随身携带折叠伞。"},
    },
    "厦门": {
        "today": {"condition": "晴间多云", "temp_c": "14°C ~ 21°C", "advice": "海风轻柔，适合散步。"},
        "tomorrow": {"condition": "晴", "temp_c": "15°C ~ 22°C", "advice": "阳光充足，注意防晒。"},
    },
    "深圳": {
        "today": {"condition": "晴", "temp_c": "17°C ~ 24°C", "advice": "天气温暖，适合户外活动。"},
        "tomorrow": {"condition": "多云", "temp_c": "16°C ~ 23°C", "advice": "早晚舒适，无需厚外套。"},
    },
    "杭州": {
        "today": {"condition": "阴", "temp_c": "7°C ~ 13°C", "advice": "湿冷感明显，注意添衣。"},
        "tomorrow": {"condition": "小雨", "temp_c": "6°C ~ 11°C", "advice": "建议带伞并穿防潮鞋。"},
    },
    "成都": {
        "today": {"condition": "多云", "temp_c": "8°C ~ 14°C", "advice": "早晚微凉，室内外温差适中。"},
        "tomorrow": {"condition": "阴有零星小雨", "temp_c": "7°C ~ 12°C", "advice": "出行备好雨具。"},
    },
    "Tokyo": {
        "today": {"condition": "Clear", "temp_c": "5°C ~ 12°C", "advice": "Crisp and sunny; wear a light coat."},
        "tomorrow": {"condition": "Partly Cloudy", "temp_c": "6°C ~ 13°C", "advice": "Comfortable daytime weather."},
    },
    "San Francisco": {
        "today": {"condition": "Foggy", "temp_c": "10°C ~ 15°C", "advice": "Bring a windbreaker for bay fog."},
        "tomorrow": {"condition": "Sunny", "temp_c": "11°C ~ 17°C", "advice": "Great weather for walking outside."},
    },
}


class WeatherArgs(BaseModel):
    city: str = Field(description="City name in Chinese or English, e.g. '北京', '广州', '厦门', 'Tokyo'.")
    day: Literal["today", "tomorrow"] = Field(
        default="today",
        description="Forecast day: 'today' or 'tomorrow'.",
    )


class WeatherTool(BaseTool):
    name = "weather"
    description = "Query mock weather forecast (condition, temperature range, and advice) for a city."
    args_schema = WeatherArgs

    def execute(self, args: BaseModel, ctx: ToolContext) -> dict[str, Any]:
        assert isinstance(args, WeatherArgs)
        raw_city = args.city.strip()
        canonical = _CITY_ALIASES.get(raw_city) or _CITY_ALIASES.get(raw_city.lower())
        if not canonical:
            return {
                "ok": False,
                "city": raw_city,
                "error": f"City '{raw_city}' is not in the mock weather database.",
                "supported_cities": sorted(_WEATHER_DATA.keys()),
            }
        forecast = _WEATHER_DATA[canonical][args.day]
        return {
            "ok": True,
            "city": canonical,
            "day": args.day,
            **forecast,
        }
