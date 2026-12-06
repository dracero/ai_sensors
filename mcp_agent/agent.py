"""
MCP Agent - Connects to external MCP servers (specifically the Weather MCP).
"""

import sys
import os
import json
import asyncio
from google.adk.agents import Agent
from langsmith import traceable
from gemini_config import get_gemini_model
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Path to external MCP server scripts
WEATHER_SERVER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "external_mcp_server", "MCP-main", "weather.py"
)
GEOCODING_SERVER_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "external_mcp_server", "MCP-main", "geocoding.py"
)

async def get_real_weather_forecast(latitude: float = 33.7360, longitude: float = -118.2938) -> dict:
    """
    Get real weather forecast using the external MCP Weather Server.
    Default coordinates are for San Pedro, CA (since NWS is US-only).
    
    Args:
        latitude: Latitude (default: San Pedro, CA)
        longitude: Longitude (default: San Pedro, CA)
        
    Returns:
        dict: The forecast result or error information.
    """
    print(f"[MCP Agent] Connecting to Weather Server at {WEATHER_SERVER_PATH}...")
    
    # Define server parameters
    server_params = StdioServerParameters(
        command=sys.executable,  # Use current python executable
        args=[WEATHER_SERVER_PATH],
        env=os.environ.copy()
    )
    
    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                
                # Call the 'get_forecast' tool provided by the server
                print(f"[MCP Agent] Requesting forecast for {latitude}, {longitude}...")
                result = await session.call_tool(
                    "get_forecast", 
                    arguments={"latitude": latitude, "longitude": longitude}
                )
                
                if result.isError:
                    return {"error": True, "message": str(result.content)}
                
                # content is a list of TextContent or ImageContent. taking the first text.
                text_content = ""
                if hasattr(result, 'content') and result.content:
                    for item in result.content:
                        if hasattr(item, 'text'):
                            text_content += item.text
                
                return {
                    "location": "San Pedro (US)",
                    "forecast_text": text_content,
                    "raw_result": str(result)
                }
                
    except Exception as e:
        print(f"[MCP Agent] Error calling Weather Server: {e}")
        return {"error": True, "message": str(e)}

# Wrapper for the synchronous tool call if needed (ADK might need sync tools depending on runner, 
# but ADK supports async tools too. We'll provide a sync wrapper just in case or usage via asyncio.run)
@traceable(name="mcp_agronomic_weather", run_type="tool")
async def get_agronomic_weather_mcp(
    latitude: float = -33.6795,
    longitude: float = -59.6669,
    location_name: str = "San Pedro",
) -> dict:
    """
    Call the external Weather MCP Server's 'get_agronomic_weather' tool
    to obtain rain forecast, soil moisture, ET0, and surface runoff estimates.
    """
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[WEATHER_SERVER_PATH],
        env=os.environ.copy(),
    )
    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(
                    "get_agronomic_weather",
                    arguments={"latitude": float(latitude), "longitude": float(longitude)},
                )
                if result.isError:
                    return {
                        "error": True,
                        "location": location_name,
                        "message": str(result.content),
                        "is_raining_soon": False,
                    }
                text_content = ""
                for item in getattr(result, "content", []) or []:
                    if hasattr(item, "text"):
                        text_content += item.text
                parsed = json.loads(text_content)
                parsed["location"] = location_name
                return parsed
    except Exception as e:
        print(f"[MCP Agent] Error calling get_agronomic_weather: {e}")
        return {
            "error": True,
            "location": location_name,
            "message": str(e),
            "is_raining_soon": False,
            "condition": "Error",
            "rain_probability": 0.0,
        }


def get_weather_forecast_tool(
    location: str = "San Pedro",
    latitude: float = -33.6795,
    longitude: float = -59.6669,
) -> dict:
    """
    Tool exposed to other agents to get weather.
    
    Args:
        location: Name of the location (ignored, uses San Pedro coords for demo)
    """
    import nest_asyncio
    
    result = None
    try:
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
        if loop.is_running():
            nest_asyncio.apply()
            result = loop.run_until_complete(get_agronomic_weather_mcp(latitude, longitude, location))
        else:
            result = loop.run_until_complete(get_agronomic_weather_mcp(latitude, longitude, location))

    except Exception as e:
        print(f"[MCP Agent] Error in tool wrapper: {e}")
        return {
            "error": True,
            "message": str(e),
            "is_raining_soon": False,
            "location": location,
            "condition": "Error"
        }

    if not result:
        return {
            "error": True,
            "message": "No result returned",
            "is_raining_soon": False,
            "location": location,
            "condition": "Unknown"
        }

    return result

@traceable(name="mcp_reverse_geocode", run_type="tool")
async def reverse_geocode_mcp(latitude: float, longitude: float) -> dict:
    """Call the external Geocoding MCP Server to resolve coordinates into a region name."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[GEOCODING_SERVER_PATH],
        env=os.environ.copy(),
    )
    fallback = f"{latitude:.4f}, {longitude:.4f}"
    try:
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(
                    "reverse_geocode",
                    arguments={"latitude": float(latitude), "longitude": float(longitude)},
                )
                if result.isError:
                    return {"error": True, "display_name": fallback, "message": str(result.content)}
                text_content = ""
                for item in getattr(result, "content", []) or []:
                    if hasattr(item, "text"):
                        text_content += item.text
                return json.loads(text_content)
    except Exception as e:
        print(f"[MCP Agent] Error calling reverse_geocode: {e}")
        return {"error": True, "display_name": fallback, "message": str(e)}


def reverse_geocode_tool(latitude: float, longitude: float) -> dict:
    """Tool exposed to ADK agents to resolve lat/lon coordinates into a region name."""
    import nest_asyncio

    try:
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
        if loop.is_running():
            nest_asyncio.apply()
        return loop.run_until_complete(reverse_geocode_mcp(latitude, longitude))
    except Exception as e:
        return {"error": True, "display_name": f"{latitude:.4f}, {longitude:.4f}", "message": str(e)}


# Define tools
MCP_TOOLS = [get_weather_forecast_tool, reverse_geocode_tool]

# Create the agent
mcp_agent = Agent(
    name="mcp_agent",
    model=get_gemini_model(),
    description="Agent that connects to external MCP servers to fetch specialized data (e.g. Weather).",
    instruction="You are the MCP Agent. Your job is to fetch real weather data from the external Weather MCP Server.",
    tools=MCP_TOOLS
)
