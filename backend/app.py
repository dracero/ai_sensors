"""
FastAPI Backend for the IoT Irrigation Multi-Agent System.

Exposes REST endpoints and a live Server-Sent Events (SSE) stream showing:
1. Incoming ESP32 MQTT signals (fadena/riego/estado)
2. Step-by-step agent processing (Sensor Server, Weather MCP, Orchestrator Gemini 3.6)
3. Outgoing MQTT commands (fadena/riego/cmd)
"""

import asyncio
import json
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from langsmith import traceable
from pydantic import BaseModel

load_dotenv()

from gemini_config import (  # noqa: E402
    get_current_key_index,
    get_gemini_model,
    get_key_count,
    init_api_keys,
    is_quota_error,
    rotate_api_key,
)

init_api_keys()

from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402

from mcp_agent.agent import (  # noqa: E402
    get_agronomic_weather_mcp,
    mcp_agent,
    reverse_geocode_mcp,
)
from mcp_sensor_server import server as sensor_server  # noqa: E402
from mqtt_agent.agent import (  # noqa: E402
    MQTT_BROKER,
    MQTT_PORT,
    MQTT_TOPIC_COMMAND,
    mqtt_agent,
    send_irrigation_command,
)
from orchestrator_agent.agent import (  # noqa: E402
    evaluate_irrigation_need,
    orchestrator_agent,
)


class AdkMessage:
    """Simple message wrapper compatible with ADK Runner.run_async."""

    def __init__(self, role: str, text: str):
        self.role = role
        self.parts = [{"text": text}]


class CommandRequest(BaseModel):
    command: str


class SimulateRequest(BaseModel):
    temperature: float = 29.5
    humidity: float = 42.0
    irrigation_active: bool = False
    client_id: str = "sim_esp32_riego"


class SettingsRequest(BaseModel):
    auto_execute: bool | None = None
    use_ai_reasoning: bool | None = None


class ChatRequest(BaseModel):
    message: str


class LocationRequest(BaseModel):
    latitude: float
    longitude: float
    name: str | None = None
    auto_resolve: bool = True


# Runtime state
_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
_recent_events: deque[dict[str, Any]] = deque(maxlen=80)
_pipeline_lock = asyncio.Lock()
_main_loop: asyncio.AbstractEventLoop | None = None
_signal_counter = 0
_shutting_down = False

_settings = {
    "auto_execute": True,
    "use_ai_reasoning": True,
}

_location = {
    "latitude": float(os.getenv("SENSOR_LAT", "-33.6795")),
    "longitude": float(os.getenv("SENSOR_LON", "-59.6669")),
    "name": os.getenv("SENSOR_LOCATION_NAME", "San Pedro, AR"),
}

_last_pipeline: dict[str, Any] = {
    "signal_id": None,
    "stage": "idle",
    "mqtt_in": None,
    "sensor_analysis": None,
    "weather": None,
    "orchestrator": None,
    "mqtt_out": None,
}

_session_service = InMemorySessionService()
_runner = Runner(
    agent=orchestrator_agent,
    app_name="irrigation_web",
    session_service=_session_service,
)


async def _emit(event_type: str, data: dict[str, Any]) -> None:
    """Broadcast an event to all connected SSE clients and store in recent history."""
    event = {
        "id": f"evt-{int(time.time() * 1000)}-{len(_recent_events)}",
        "type": event_type,
        "timestamp": time.time(),
        "data": data,
    }
    _recent_events.append(event)
    dead: list[asyncio.Queue[dict[str, Any]]] = []
    for queue in list(_subscribers):
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            dead.append(queue)
    for q in dead:
        _subscribers.discard(q)


def _analyze_reading(entry: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute trend vs previous reading and basic sensor anomaly checks."""
    temp = entry.get("temperature")
    hum = entry.get("humidity")
    vpd = entry.get("vpd_kpa")

    temp_delta = None
    hum_delta = None
    if len(history) >= 2:
        prev = history[-2]
        if prev.get("temperature") is not None and temp is not None:
            temp_delta = round(temp - prev["temperature"], 2)
        if prev.get("humidity") is not None and hum is not None:
            hum_delta = round(hum - prev["humidity"], 2)

    anomaly = None
    if temp is not None and (temp < -20 or temp > 70):
        anomaly = f"Temperatura fuera de rango físico ({temp}°C)"
    elif hum is not None and (hum < 0 or hum > 100):
        anomaly = f"Humedad fuera de rango ({hum}%)"

    stress_level = "normal"
    if vpd is not None:
        if vpd > 1.6:
            stress_level = "alto"
        elif vpd > 1.1:
            stress_level = "moderado"
        else:
            stress_level = "bajo"

    return {
        "temperature": temp,
        "humidity": hum,
        "vpd_kpa": vpd,
        "stress_level": stress_level,
        "temp_delta": temp_delta,
        "hum_delta": hum_delta,
        "anomaly": anomaly,
        "history_count": len(history),
    }


@traceable(name="orchestrator_gemini", run_type="llm")
async def _run_orchestrator_prompt(prompt: str, signal_id: str) -> dict[str, Any]:
    """Run the Gemini 3.6 Orchestrator Agent and emit tool-call trace steps."""
    session = await _session_service.create_session(
        app_name="irrigation_web",
        user_id="web_pipeline",
    )
    max_attempts = max(1, get_key_count())
    tool_calls: list[dict[str, Any]] = []
    final_text = ""

    for attempt in range(max_attempts):
        tool_calls.clear()
        final_text = ""
        try:
            async for event in _runner.run_async(
                session_id=session.id,
                user_id="web_pipeline",
                new_message=AdkMessage(role="user", text=prompt),
            ):
                content = getattr(event, "content", None)
                parts = getattr(content, "parts", None) if content else None
                if not parts:
                    continue
                for part in parts:
                    fn_call = getattr(part, "function_call", None)
                    if fn_call:
                        call_info = {
                            "tool": getattr(fn_call, "name", "unknown"),
                            "args": dict(getattr(fn_call, "args", {}) or {}),
                        }
                        tool_calls.append(call_info)
                        await _emit(
                            "agent_step",
                            {
                                "signal_id": signal_id,
                                "agent": "orchestrator_agent",
                                "stage": "tool_call",
                                "status": "running",
                                "detail": f"Llamando a {call_info['tool']}()",
                                "payload": call_info,
                            },
                        )
                    fn_resp = getattr(part, "function_response", None)
                    if fn_resp:
                        resp_info = {
                            "tool": getattr(fn_resp, "name", "unknown"),
                            "response": getattr(fn_resp, "response", None),
                        }
                        await _emit(
                            "agent_step",
                            {
                                "signal_id": signal_id,
                                "agent": "orchestrator_agent",
                                "stage": "tool_result",
                                "status": "completed",
                                "detail": f"Respuesta de {resp_info['tool']}()",
                                "payload": resp_info,
                            },
                        )
                    text = getattr(part, "text", None)
                    if text:
                        final_text += text
            return {
                "mode": "gemini_ai",
                "model": get_gemini_model(),
                "key_index": get_current_key_index() + 1,
                "tool_calls": tool_calls,
                "reasoning": final_text.strip(),
            }
        except Exception as exc:
            if is_quota_error(exc) and attempt < max_attempts - 1:
                new_idx = rotate_api_key([orchestrator_agent, mqtt_agent, mcp_agent])
                await _emit(
                    "system",
                    {
                        "signal_id": signal_id,
                        "level": "warn",
                        "message": f"API key agotada; rotando a clave #{new_idx}/{max_attempts}",
                        "gemini": {
                            "model": get_gemini_model(),
                            "key_count": max_attempts,
                            "active_key_index": new_idx,
                        },
                    },
                )
                continue
            raise

    return {
        "mode": "gemini_ai",
        "model": get_gemini_model(),
        "key_index": get_current_key_index() + 1,
        "tool_calls": tool_calls,
        "reasoning": final_text.strip(),
    }


@traceable(name="esp32_signal_pipeline", run_type="chain")
async def _process_signal_pipeline(entry: dict[str, Any]) -> None:
    """Emit MQTT input immediately on arrival, then run the multi-agent pipeline."""
    global _signal_counter, _last_pipeline

    _signal_counter += 1
    signal_id = f"sig-{_signal_counter}"

    # 1. Emit MQTT Input & Sensor Analysis IMMEDIATELY (do not wait behind _pipeline_lock)
    await _emit(
        "mqtt_in",
        {
            "signal_id": signal_id,
            "topic": entry.get("topic", sensor_server.MQTT_TOPIC_SENSOR),
            "broker": f"{MQTT_BROKER}:{MQTT_PORT}",
            "payload": entry,
        },
    )

    history = sensor_server.get_sensor_history(20)
    analysis = _analyze_reading(entry, history)
    await _emit(
        "agent_step",
        {
            "signal_id": signal_id,
            "agent": "mcp_sensor_server",
            "stage": "sensor_analysis",
            "status": "completed",
            "detail": (
                f"Temp {analysis['temperature']}°C, Hum {analysis['humidity']}%, "
                f"VPD {analysis['vpd_kpa']} kPa (estrés {analysis['stress_level']})"
            ),
            "payload": analysis,
        },
    )

    async with _pipeline_lock:
        _last_pipeline = {
            "signal_id": signal_id,
            "stage": "sensor_analysis",
            "mqtt_in": entry,
            "sensor_analysis": analysis,
            "weather": None,
            "orchestrator": None,
            "mqtt_out": None,
        }

        # 3. Weather MCP / Agronomic & Runoff check
        _last_pipeline["stage"] = "weather"
        loc_name = _location["name"]
        await _emit(
            "agent_step",
            {
                "signal_id": signal_id,
                "agent": "mcp_agent",
                "stage": "weather",
                "status": "running",
                "detail": f"Consultando MCP Clima/Escurrimiento para {loc_name} ({_location['latitude']:.4f}, {_location['longitude']:.4f})...",
                "payload": None,
            },
        )
        forecast = await get_agronomic_weather_mcp(
            latitude=_location["latitude"],
            longitude=_location["longitude"],
            location_name=loc_name,
        )
        _last_pipeline["weather"] = forecast
        await _emit(
            "agent_step",
            {
                "signal_id": signal_id,
                "agent": "mcp_agent",
                "stage": "weather",
                "status": "completed",
                "detail": (
                    f"{forecast.get('condition', 'N/A')} | Lluvia: {forecast.get('rain_probability', 0)}% | "
                    f"Escurrimiento est.: {forecast.get('estimated_runoff_mm', 0)} mm "
                    f"(riesgo {forecast.get('irrigation_runoff_risk_pct', 0)}%)"
                ),
                "payload": forecast,
            },
        )

        # 4. Orchestrator Agent decision (Sensor + Runoff + Soil Moisture + Weather)
        _last_pipeline["stage"] = "orchestrator"
        await _emit(
            "agent_step",
            {
                "signal_id": signal_id,
                "agent": "orchestrator_agent",
                "stage": "orchestrator",
                "status": "running",
                "detail": (
                    f"Analizando señal, escurrimiento y suelo con {get_gemini_model()}..."
                    if _settings["use_ai_reasoning"]
                    else "Evaluando reglas agronómicas y escurrimiento..."
                ),
                "payload": None,
            },
        )

        evaluation = await asyncio.to_thread(evaluate_irrigation_need)
        runoff_risk = float(forecast.get("irrigation_runoff_risk_pct") or 0.0)
        surface_sm = float(forecast.get("soil_moisture_surface") or 0.0)
        rain_soon = bool(forecast.get("is_raining_soon", False))

        # Agronomic + runoff guardrails on top of sensor thresholds
        recommended_cmd = "regar" if evaluation.get("needs_irrigation") else "no_regar"
        agronomic_reason = evaluation.get("reason", "")
        if analysis.get("anomaly"):
            recommended_cmd = "no_regar"
            agronomic_reason = f"Anomalía de sensor: {analysis['anomaly']}"
        elif rain_soon:
            recommended_cmd = "no_regar"
            agronomic_reason = (
                f"Pronóstico de lluvia ({forecast.get('rain_probability', 0)}%, "
                f"{forecast.get('precip_next_6h_mm', 0)} mm en 6h) — se suspende riego."
            )
        elif runoff_risk >= 65.0 or surface_sm >= 0.38:
            recommended_cmd = "no_regar"
            agronomic_reason = (
                f"Alto riesgo de escurrimiento ({runoff_risk}%) o suelo superficial saturado "
                f"({surface_sm} m³/m³) — regar generaría pérdida por escorrentía."
            )

        orchestrator_result: dict[str, Any] = {
            "mode": "agronomic_heuristic",
            "model": get_gemini_model(),
            "recommended_command": recommended_cmd,
            "evaluation": evaluation,
            "reasoning": agronomic_reason,
            "tool_calls": [],
        }

        if _settings["use_ai_reasoning"] and not analysis.get("anomaly"):
            prompt = (
                "Llegó una nueva señal del ESP32. Evalúa si corresponde 'regar' o 'no_regar' considerando "
                "los datos del sensor, el pronóstico de lluvia y los datos de escurrimiento/suelo obtenidos por el MCP. "
                "Responde en español en máximo 3 líneas e incluye al final 'DECISION: regar' o 'DECISION: no_regar'.\n"
                f"- Ubicación: {loc_name} ({_location['latitude']:.4f}, {_location['longitude']:.4f})\n"
                f"- Sensor ESP32: Temp={entry.get('temperature')}°C (delta {analysis.get('temp_delta')}), "
                f"Hum={entry.get('humidity')}% (delta {analysis.get('hum_delta')}), VPD={analysis.get('vpd_kpa')} kPa\n"
                f"- Clima MCP: {forecast.get('condition')}, prob. lluvia={forecast.get('rain_probability')}%, "
                f"precipitación 6h={forecast.get('precip_next_6h_mm')} mm, viento={forecast.get('wind_speed_kmh')} km/h\n"
                f"- Hidrología/Suelo MCP: escurrimiento est.={forecast.get('estimated_runoff_mm')} mm, "
                f"riesgo escurrimiento={runoff_risk}%, humedad suelo sup.={surface_sm} m³/m³, "
                f"raíz={forecast.get('soil_moisture_root')} m³/m³, ET0 6h={forecast.get('et0_next_6h_mm')} mm\n"
                f"- Evaluación base: {recommended_cmd} ({agronomic_reason})"
            )
            try:
                ai_res = await asyncio.wait_for(_run_orchestrator_prompt(prompt, signal_id), timeout=35.0)
                orchestrator_result.update(ai_res)
                txt_upper = (ai_res.get("reasoning") or "").upper()
                if "DECISION: NO_REGAR" in txt_upper:
                    recommended_cmd = "no_regar"
                elif "DECISION: REGAR" in txt_upper and not rain_soon and runoff_risk < 65.0:
                    recommended_cmd = "regar"
                orchestrator_result["recommended_command"] = recommended_cmd
                # Rotate key round-robin after each AI call to distribute quota across all keys
                new_idx = rotate_api_key([orchestrator_agent, mqtt_agent, mcp_agent])
                if new_idx is not None:
                    await _emit(
                        "system",
                        {
                            "signal_id": signal_id,
                            "level": "info",
                            "message": f"Rotación preventiva de Gemini key -> #{new_idx}/{get_key_count()}",
                            "gemini": {
                                "model": get_gemini_model(),
                                "key_count": get_key_count(),
                                "active_key_index": new_idx,
                            },
                        },
                    )
            except Exception as exc:
                orchestrator_result["ai_error"] = str(exc)

        _last_pipeline["orchestrator"] = orchestrator_result
        await _emit(
            "agent_step",
            {
                "signal_id": signal_id,
                "agent": "orchestrator_agent",
                "stage": "orchestrator",
                "status": "completed",
                "detail": f"Decisión: {recommended_cmd.upper()} ({orchestrator_result['mode']})",
                "payload": orchestrator_result,
            },
        )

        # 5. MQTT Output via MQTT Agent
        _last_pipeline["stage"] = "mqtt_out"
        if _settings["auto_execute"]:
            cmd_res = await asyncio.to_thread(send_irrigation_command, recommended_cmd)
            out_data = {
                "signal_id": signal_id,
                "agent": "mqtt_agent",
                "topic": MQTT_TOPIC_COMMAND,
                "command": recommended_cmd,
                "sent": cmd_res.get("success", False),
                "detail": cmd_res.get("message", ""),
                "auto_execute": True,
            }
        else:
            out_data = {
                "signal_id": signal_id,
                "agent": "mqtt_agent",
                "topic": MQTT_TOPIC_COMMAND,
                "command": recommended_cmd,
                "sent": False,
                "detail": "Auto-ejecución desactivada; comando sugerido sin enviar.",
                "auto_execute": False,
            }

        _last_pipeline["mqtt_out"] = out_data
        _last_pipeline["stage"] = "completed"
        await _emit("mqtt_out", out_data)


def _on_mqtt_sensor_message(entry: dict[str, Any]) -> None:
    """Thread-safe bridge from paho-mqtt callback thread to FastAPI asyncio loop."""
    if _main_loop and not _main_loop.is_closed():
        _main_loop.call_soon_threadsafe(
            lambda: asyncio.create_task(_process_signal_pipeline(entry))
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _main_loop, _shutting_down
    _shutting_down = False
    _main_loop = asyncio.get_running_loop()
    sensor_server.register_message_listener(_on_mqtt_sensor_message)
    await asyncio.to_thread(sensor_server.start_mqtt_listener)
    yield
    _shutting_down = True
    for q in list(_subscribers):
        try:
            q.put_nowait({"type": "_shutdown"})
        except asyncio.QueueFull:
            pass
    await asyncio.to_thread(sensor_server.stop_mqtt_listener)


app = FastAPI(
    title="IoT Irrigation Multi-Agent API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/status")
async def get_status() -> dict[str, Any]:
    """Return full system snapshot for dashboard initialization."""
    return {
        "mqtt": {
            "connected": sensor_server.is_mqtt_connected(),
            "broker": MQTT_BROKER,
            "port": MQTT_PORT,
            "sensor_topic": sensor_server.MQTT_TOPIC_SENSOR,
            "command_topic": MQTT_TOPIC_COMMAND,
            "tls": sensor_server.MQTT_TLS,
        },
        "gemini": {
            "model": get_gemini_model(),
            "key_count": get_key_count(),
            "active_key_index": get_current_key_index() + 1,
        },
        "settings": _settings,
        "location": _location,
        "azure_maps_key": os.getenv("AZURE_MAPS_KEY", ""),
        "sensor": sensor_server.get_sensor_data(),
        "history": sensor_server.get_sensor_history(20),
        "last_pipeline": _last_pipeline,
        "recent_events": list(_recent_events),
    }


@app.get("/api/stream")
async def stream_events():
    """Server-Sent Events stream of live MQTT inputs, agent steps, and MQTT outputs."""
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
    _subscribers.add(queue)

    async def event_generator():
        try:
            snapshot = {
                "id": f"snap-{int(time.time() * 1000)}",
                "type": "snapshot",
                "timestamp": time.time(),
                "data": await get_status(),
            }
            yield f"event: snapshot\ndata: {json.dumps(snapshot)}\n\n"

            while not _shutting_down:
                try:
                    evt = await asyncio.wait_for(queue.get(), timeout=2.0)
                    if evt.get("type") == "_shutdown":
                        break
                    yield f"event: {evt['type']}\ndata: {json.dumps(evt)}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            _subscribers.discard(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.post("/api/command")
async def post_command(req: CommandRequest) -> dict[str, Any]:
    """Manually send an irrigation command ('regar', 'no_regar', 'reset') to ESP32."""
    cmd = req.command.strip()
    result = await asyncio.to_thread(send_irrigation_command, cmd)
    if not result.get("success"):
        raise HTTPException(status_code=400, detail=result.get("message", "Command failed"))

    await _emit(
        "mqtt_out",
        {
            "signal_id": "manual",
            "agent": "mqtt_agent",
            "topic": MQTT_TOPIC_COMMAND,
            "command": cmd,
            "sent": True,
            "detail": result.get("message", ""),
            "auto_execute": False,
        },
    )
    return result


@app.post("/api/simulate")
async def post_simulate(req: SimulateRequest) -> dict[str, Any]:
    """Inject a simulated ESP32 signal directly into the pipeline for visual testing."""
    vpd = sensor_server._compute_vpd(req.temperature, req.humidity)
    now = time.time()
    entry = {
        "temperature": req.temperature,
        "humidity": req.humidity,
        "vpd_kpa": vpd,
        "client_id": req.client_id,
        "irrigation_active": req.irrigation_active,
        "last_update": now,
        "topic": sensor_server.MQTT_TOPIC_SENSOR,
        "simulated": True,
    }
    with sensor_server._lock:
        sensor_server._sensor_data["temperature"] = req.temperature
        sensor_server._sensor_data["humidity"] = req.humidity
        sensor_server._sensor_data["vpd_kpa"] = vpd
        sensor_server._sensor_data["client_id"] = req.client_id
        sensor_server._sensor_data["irrigation_active"] = req.irrigation_active
        sensor_server._sensor_data["last_update"] = now
        sensor_server._sensor_history.append(entry)

    asyncio.create_task(_process_signal_pipeline(entry))
    return {"ok": True, "entry": entry}


@app.post("/api/settings")
async def post_settings(req: SettingsRequest) -> dict[str, Any]:
    """Update runtime pipeline settings."""
    if req.auto_execute is not None:
        _settings["auto_execute"] = req.auto_execute
    if req.use_ai_reasoning is not None:
        _settings["use_ai_reasoning"] = req.use_ai_reasoning
    await _emit("system", {"level": "info", "message": "Configuración actualizada", "settings": _settings})
    return {"ok": True, "settings": _settings}


@app.post("/api/location")
async def post_location(req: LocationRequest) -> dict[str, Any]:
    """Update sensor coordinates and resolve region name via Geocoding MCP when requested."""
    lat = round(req.latitude, 6)
    lon = round(req.longitude, 6)
    geo_res: dict[str, Any] | None = None

    if req.auto_resolve or not (req.name and req.name.strip()):
        geo_res = await reverse_geocode_mcp(lat, lon)
        resolved_name = geo_res.get("display_name") or f"{lat}, {lon}"
    else:
        resolved_name = req.name.strip()

    _location["latitude"] = lat
    _location["longitude"] = lon
    _location["name"] = resolved_name
    await _emit(
        "system",
        {
            "level": "info",
            "message": f"Ubicación (Geocoding MCP): {_location['name']} ({lat}, {lon})",
            "location": _location,
            "geocoding": geo_res,
        },
    )
    return {"ok": True, "location": _location, "geocoding": geo_res}


@app.post("/api/chat")
@traceable(name="web_chat", run_type="chain")
async def post_chat(req: ChatRequest) -> dict[str, Any]:
    """Chat with the Orchestrator Agent with automatic API key rotation."""
    text = req.message.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty message")
    res = await _run_orchestrator_prompt(text, signal_id="chat")
    return res


# Serve built Astro frontend if present
_frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")
