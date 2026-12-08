"""
Geocoding MCP Server - Reverse geocoding for sensor coordinates.

Uses Microsoft Azure Maps Search API when AZURE_MAPS_KEY is configured,
falling back to OpenStreetMap Nominatim (free, no API key required).
"""

import json
import os
import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("geocoding")

NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
AZURE_REVERSE_URL = "https://atlas.microsoft.com/search/address/reverse/json"


def _format_region_name(city: str | None, state: str | None, country: str | None, fallback: str) -> str:
    parts: list[str] = []
    for p in (city, state, country):
        if p and p not in parts:
            parts.append(p)
    return ", ".join(parts) if parts else fallback


@mcp.tool()
async def reverse_geocode(latitude: float, longitude: float) -> str:
    """Resolve geographic coordinates into a human-readable city/region/country name."""
    azure_key = os.getenv("AZURE_MAPS_KEY", "").strip()
    coords_fallback = f"{latitude:.4f}, {longitude:.4f}"

    async with httpx.AsyncClient() as client:
        if azure_key:
            try:
                resp = await client.get(
                    AZURE_REVERSE_URL,
                    params={
                        "api-version": "1.0",
                        "query": f"{latitude},{longitude}",
                        "subscription-key": azure_key,
                        "language": "es-ES",
                    },
                    timeout=15.0,
                )
                resp.raise_for_status()
                data = resp.json()
                addresses = data.get("addresses", [])
                if addresses:
                    addr = addresses[0].get("address", {})
                    city = addr.get("municipality") or addr.get("localName") or addr.get("municipalitySubdivision")
                    state = addr.get("countrySubdivisionName") or addr.get("countrySubdivision")
                    country = addr.get("country")
                    display = _format_region_name(city, state, country, coords_fallback)
                    return json.dumps({
                        "error": False,
                        "provider": "azure_maps",
                        "search_query": f"GET {AZURE_REVERSE_URL}?query={latitude},{longitude}",
                        "latitude": latitude,
                        "longitude": longitude,
                        "city": city,
                        "state": state,
                        "country": country,
                        "display_name": display,
                    })
            except Exception:
                pass

        try:
            resp = await client.get(
                NOMINATIM_URL,
                params={
                    "format": "jsonv2",
                    "lat": latitude,
                    "lon": longitude,
                    "accept-language": "es",
                },
                headers={"User-Agent": "ai-sensors-iot/1.0"},
                timeout=15.0,
            )
            resp.raise_for_status()
            data = resp.json()
            addr = data.get("address", {})
            city = (
                addr.get("city")
                or addr.get("town")
                or addr.get("village")
                or addr.get("municipality")
                or addr.get("county")
                or addr.get("state_district")
            )
            state = addr.get("state") or addr.get("region")
            country = addr.get("country")
            display = _format_region_name(city, state, country, data.get("display_name", coords_fallback))
            return json.dumps({
                "error": False,
                "provider": "nominatim",
                "search_query": f"GET {NOMINATIM_URL}?lat={latitude}&lon={longitude}",
                "latitude": latitude,
                "longitude": longitude,
                "city": city,
                "state": state,
                "country": country,
                "display_name": display,
            })
        except Exception as exc:
            return json.dumps({
                "error": True,
                "provider": "none",
                "latitude": latitude,
                "longitude": longitude,
                "display_name": coords_fallback,
                "message": str(exc),
            })


if __name__ == "__main__":
    mcp.run(transport="stdio")
