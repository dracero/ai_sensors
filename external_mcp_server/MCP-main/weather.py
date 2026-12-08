from typing import Any
import json
import httpx
from mcp.server.fastmcp import FastMCP

# Initialize FastMCP server
mcp = FastMCP("weather")

# Constants
NWS_API_BASE = "https://api.weather.gov"
OPEN_METEO_BASE = "https://api.open-meteo.com/v1/forecast"
USER_AGENT = "weather-app/1.0"

async def make_nws_request(url: str) -> dict[str, Any] | None:
    """Make a request to the NWS API with proper error handling."""
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/geo+json"
    }
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(url, headers=headers, timeout=30.0)
            response.raise_for_status()
            return response.json()
        except Exception:
            return None

def format_alert(feature: dict) -> str:
    """Format an alert feature into a readable string."""
    props = feature["properties"]
    return f"""
Event: {props.get('event', 'Unknown')}
Area: {props.get('areaDesc', 'Unknown')}
Severity: {props.get('severity', 'Unknown')}
Description: {props.get('description', 'No description available')}
Instructions: {props.get('instruction', 'No specific instructions provided')}
"""

@mcp.tool()
async def get_alerts(state: str) -> str:
    """Get weather alerts for a US state.

    Args:
        state: Two-letter US state code (e.g. CA, NY)
    """
    url = f"{NWS_API_BASE}/alerts/active/area/{state}"
    data = await make_nws_request(url)

    if not data or "features" not in data:
        return "Unable to fetch alerts or no alerts found."

    if not data["features"]:
        return "No active alerts for this state."

    alerts = [format_alert(feature) for feature in data["features"]]
    return "\n---\n".join(alerts)

@mcp.tool()
async def get_forecast(latitude: float, longitude: float) -> str:
    """Get weather forecast for a location.

    Args:
        latitude: Latitude of the location
        longitude: Longitude of the location
    """
    # First get the forecast grid endpoint
    points_url = f"{NWS_API_BASE}/points/{latitude},{longitude}"
    points_data = await make_nws_request(points_url)

    if not points_data:
        return "Unable to fetch forecast data for this location."

    # Get the forecast URL from the points response
    forecast_url = points_data["properties"]["forecast"]
    forecast_data = await make_nws_request(forecast_url)

    if not forecast_data:
        return "Unable to fetch detailed forecast."

    # Format the periods into a readable forecast
    periods = forecast_data["properties"]["periods"]
    forecasts = []
    for period in periods[:5]:  # Only show next 5 periods
        forecast = f"""
{period['name']}:
Temperature: {period['temperature']}°{period['temperatureUnit']}
Wind: {period['windSpeed']} {period['windDirection']}
Forecast: {period['detailedForecast']}
"""
        forecasts.append(forecast)

    return "\n---\n".join(forecasts)


@mcp.tool()
async def get_agronomic_weather(latitude: float, longitude: float) -> str:
    """Get global weather, rain forecast, soil moisture, ET0, and surface runoff estimate via Open-Meteo.

    Args:
        latitude: Latitude of the sensor location
        longitude: Longitude of the sensor location
    """
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m,cloud_cover,weather_code",
        "hourly": "precipitation_probability,precipitation,rain,soil_moisture_0_to_1cm,soil_moisture_3_to_9cm,soil_moisture_9_to_27cm,et0_fao_evapotranspiration,evapotranspiration,soil_temperature_0cm,vapor_pressure_deficit",
        "forecast_days": 1,
        "timezone": "auto",
    }
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.get(OPEN_METEO_BASE, params=params, timeout=20.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return json.dumps({"error": True, "message": str(exc)})

    current = data.get("current", {})
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])

    # Find index matching current hour (or 0)
    idx = 0
    cur_time = current.get("time", "")[:13]
    for i, t in enumerate(times):
        if t.startswith(cur_time):
            idx = i
            break

    def _next_slice(key: str, count: int = 6) -> list[float]:
        arr = hourly.get(key, [])
        return [v for v in arr[idx : idx + count] if v is not None]

    rain_probs = _next_slice("precipitation_probability", 6)
    precip_mm = _next_slice("precipitation", 6)
    sm_surface = _next_slice("soil_moisture_0_to_1cm", 3)
    sm_root = _next_slice("soil_moisture_3_to_9cm", 3)
    sm_deep = _next_slice("soil_moisture_9_to_27cm", 3)
    et0_vals = _next_slice("et0_fao_evapotranspiration", 6)
    soil_temp = _next_slice("soil_temperature_0cm", 1)

    max_rain_prob = max(rain_probs) if rain_probs else 0.0
    total_precip_6h = round(sum(precip_mm), 2)
    surface_moisture = round(sm_surface[0], 3) if sm_surface else 0.0
    root_moisture = round(sm_root[0], 3) if sm_root else 0.0
    deep_moisture = round(sm_deep[0], 3) if sm_deep else 0.0
    et0_6h = round(sum(et0_vals), 2)

    # Estimate surface runoff (escurrimiento) from rainfall + soil saturation (SCS-CN inspired)
    # Higher surface moisture (>0.35 m3/m3) reduces infiltration capacity and increases runoff ratio.
    saturation_ratio = min(1.0, max(0.0, surface_moisture / 0.45))
    effective_rain = total_precip_6h + (current.get("rain", 0.0) or 0.0)
    runoff_mm = round(effective_rain * (0.15 + 0.65 * (saturation_ratio ** 1.5)), 2)
    # Also estimate runoff risk if we irrigate right now (0-100%)
    irrigation_runoff_risk = round(min(100.0, max(0.0, (saturation_ratio * 75.0) + (max_rain_prob * 0.25))), 1)

    wmo_code = current.get("weather_code", 0)
    if wmo_code in (51, 53, 55, 61, 63, 65, 80, 81, 82, 95, 96, 99):
        condition = "Lluvia / Tormenta"
    elif wmo_code in (1, 2, 3):
        condition = "Parcialmente nublado"
    elif wmo_code in (45, 48):
        condition = "Niebla"
    else:
        condition = "Despejado"

    is_raining_soon = (max_rain_prob >= 50.0) or (total_precip_6h >= 1.0) or ((current.get("rain") or 0.0) > 0.0)

    payload = {
        "error": False,
        "search_query": f"GET {OPEN_METEO_BASE}?latitude={latitude}&longitude={longitude}&forecast_days=1",
        "latitude": data.get("latitude", latitude),
        "longitude": data.get("longitude", longitude),
        "elevation_m": data.get("elevation"),
        "timezone": data.get("timezone"),
        "condition": condition,
        "is_raining_soon": is_raining_soon,
        "rain_probability": max_rain_prob,
        "precip_next_6h_mm": total_precip_6h,
        "current_temp_c": current.get("temperature_2m"),
        "current_humidity_pct": current.get("relative_humidity_2m"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "cloud_cover_pct": current.get("cloud_cover"),
        "soil_moisture_surface": surface_moisture,
        "soil_moisture_root": root_moisture,
        "soil_moisture_deep": deep_moisture,
        "soil_temp_c": soil_temp[0] if soil_temp else None,
        "et0_next_6h_mm": et0_6h,
        "estimated_runoff_mm": runoff_mm,
        "irrigation_runoff_risk_pct": irrigation_runoff_risk,
    }
    return json.dumps(payload)


if __name__ == "__main__":
    # Initialize and run the server
    mcp.run(transport='stdio')