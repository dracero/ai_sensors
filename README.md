# 🌱 Sistema IoT de Control de Riego Inteligente

Sistema multi-agente basado en Google ADK (Agent Development Kit) que controla automáticamente el riego de plantas utilizando un ESP32 con sensor DHT22, comunicación MQTT y agentes de IA para toma de decisiones.

## 📋 Tabla de Contenidos

- [Descripción General](#-descripción-general)
- [Arquitectura del Sistema](#-arquitectura-del-sistema)
- [Componentes](#-componentes)
- [Requisitos](#-requisitos)
- [Instalación](#-instalación)
- [Configuración](#-configuración)
- [Ejecución](#-ejecución)
- [Modos de Operación](#-modos-de-operación)
- [ESP32 - Hardware y Simulación](#-esp32---hardware-y-simulación)
- [Lógica de Decisión](#-lógica-de-decisión)
- [Diagramas](#-diagramas)

## 🎯 Descripción General

Este proyecto implementa un sistema de riego inteligente que:

1. **Lee datos ambientales** de un sensor DHT22 conectado a un ESP32
2. **Transmite datos** vía MQTT sobre TLS a EMQX Cloud Serverless (con **QoS 0**, entrega como máximo una vez / *at-most-once* sin confirmación)
3. **Calcula variables agronómicas** como **VPD** (*Vapor Pressure Deficit* / déficit de presión de vapor) y **escurrimiento superficial**
4. **Analiza condiciones** usando múltiples agentes de IA (Google Gemini 3.6) mediante **MCP** (*Model Context Protocol*)
5. **Consulta pronóstico del clima, humedad de suelo y ET0** (*evapotranspiración de referencia*) para las coordenadas elegidas en el mapa
6. **Toma decisiones automáticas** sobre cuándo regar y **envía comandos** al ESP32 para activar/desactivar el riego, mostrando todo el flujo en vivo vía **SSE** (*Server-Sent Events*) en el dashboard Astro


## 🏗️ Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SISTEMA DE RIEGO IoT                         │
└─────────────────────────────────────────────────────────────────────┘

┌──────────────────┐       MQTT (TLS)      ┌──────────────────────────┐
│   ESP32 + DHT22  │◄──────────────────────►│   Broker EMQX Cloud      │
│                  │      Puerto 8883       │ (af18b151...emqxsl.com)  │
│  • Sensor Temp   │                        └──────────────────────────┘
│  • Sensor Humid  │                                    ▲
│  • Relay/Bomba   │                                    │
└──────────────────┘                                    │ MQTT Subscribe
                                                        │
                    ┌───────────────────────────────────┴─────────┐
                    │                                             │
            ┌───────▼────────┐                           ┌────────┴────────┐
            │  MCP Sensor    │                           │   MQTT Agent    │
            │    Server      │                           │                 │
            │(MQTT Subscribe) │                           │ (MQTT Publish)  │
            │  • Recibe datos│                           │ • "regar"       │
            │  • Calcula VPD │                           │ • "no_regar"    │
            └───────┬────────┘                           └────────▲────────┘
                    │                                             │
                    │ Provee datos e historial                    │
                    │                                             │
            ┌───────▼─────────────────────────────────────────────┴────────┐
            │              ORCHESTRATOR AGENT (Gemini 3.6)                 │
            │                                                              │
            │  • Evalúa temp, humedad, VPD, anomalías y escurrimiento      │
            │  • Consulta pronóstico y suelo para coordenadas del mapa     │
            │  • Toma decisión de riego y explica el razonamiento          │
            └───────────────┬───────────────────────────────┬──────────────┘
                            │                               │
                            │ Consulta clima/suelo          │ Stream SSE + REST
                            │                               │
                    ┌───────▼────────┐             ┌────────▼───────────────┐
                    │   MCP Agent    │             │  Backend FastAPI       │
                    │                │             │  (backend/app.py)      │
                    │ • Weather MCP  │             │  + Frontend Astro      │
                    │ • Open-Meteo   │             │  + Mapa Azure/OSM      │
                    └────────────────┘             └────────────────────────┘
```


## 🧩 Componentes

### 1. **ESP32 con MicroPython** (`esp32/`)

Hardware IoT que ejecuta el código de sensores y control:

- **Archivo**: `esp32/main.py`
- **Sensor**: DHT22 (temperatura y humedad)
- **Comunicación**: MQTT (publica datos, recibe comandos)
- **Control**: Relay/LED para activar bomba de riego
- **Diagrama**: `esp32/diagram.json` (para simulación en Wokwi)

**Funciones principales**:
- Lee temperatura y humedad cada 10 segundos
- Publica datos JSON al topic `fadena/riego/estado` (QoS 0 — *Quality of Service* nivel 0)
- Escucha comandos en el topic `fadena/riego/cmd` (QoS 0)
- Controla relay según comando recibido (`regar`, `no_regar`, `reset`)
- Reconexión automática ante fallos de red con limpieza de memoria (`gc.collect()`)

### 2. **MCP Sensor Server** (`mcp_sensor_server/`)

Servidor que actúa como puente entre MQTT y los agentes ADK:

- **Archivo**: `mcp_sensor_server/server.py`
- **Función**: Suscribe al broker MQTT, calcula VPD (`_compute_vpd` → `vpd_kpa`), mantiene un buffer de historial (`deque(maxlen=50)`) y notifica en tiempo real a los listeners SSE mediante `register_message_listener()`
- **Expone herramientas**:
  - `get_sensor_data()`: Obtiene temp, humedad, `vpd_kpa` y antigüedad de la lectura
  - `get_temperature()`: Solo temperatura
  - `get_humidity()`: Solo humedad
  - `get_sensor_history(limit=20)`: Historial reciente de lecturas
  - `is_mqtt_connected()`: Estado de conexión
  - `get_weather_forecast(location)`: Pronóstico de respaldo para modo offline/demo

### 3. **MQTT Agent** (`mqtt_agent/`)

Agente ADK especializado en comunicación MQTT:

- **Archivo**: `mqtt_agent/agent.py`
- **Modelo**: Gemini 3.6 Flash (`GEMINI_MODEL`)
- **Función**: Envía comandos de riego al ESP32
- **Herramientas**:
  - `send_irrigation_command(command)`: Envía "regar", "no_regar" o "reset"
  - `get_mqtt_status()`: Estado del sistema MQTT

### 4. **MCP Agent** (`mcp_agent/`)

Agente que conecta mediante **MCP** (*Model Context Protocol*, paquete `mcp` v1.25.0) con servidores externos:

- **Archivo**: `mcp_agent/agent.py`
- **Modelo**: Gemini 3.6 Flash (`GEMINI_MODEL`)
- **Función**: Consulta pronóstico de lluvia, humedad del suelo a 3 profundidades, ET0 y escurrimiento para las coordenadas seleccionadas
- **Servidor externo**: `external_mcp_server/MCP-main/weather.py` (`FastMCP`, iniciado automáticamente por `mcp_agent` vía stdio; no requiere abrir otra terminal)
- **APIs**: **Open-Meteo** (cobertura global gratuita para `get_agronomic_weather(latitude, longitude)`) y **National Weather Service (NWS)** para alertas/pronósticos en EE.UU. (`get_forecast`, `get_alerts`)
- **Herramientas**: `get_agronomic_weather_mcp(latitude, longitude, location_name)` y `get_weather_forecast_tool(...)`


### 5. **Orchestrator Agent** (`orchestrator_agent/`)

Agente principal que coordina todo el sistema:

- **Archivo**: `orchestrator_agent/agent.py`
- **Modelo**: Gemini 3.6 Flash (`GEMINI_MODEL`)
- **Función**: Toma decisiones inteligentes de riego
- **Herramientas**:
  - `evaluate_irrigation_need()`: Evalúa si se necesita regar
  - `execute_irrigation_decision()`: Evalúa y ejecuta automáticamente
  - `set_irrigation_thresholds()`: Ajusta umbrales
  - `get_system_status()`: Estado completo del sistema

### 6. **Configuración Gemini y Rotación de Claves** (`gemini_config.py`)

Módulo compartido que lee `GEMINI_MODEL` y la lista de claves separadas por coma en `GEMINI_API_KEY`:

- Detecta errores de cuota o límite (`429`, `RESOURCE_EXHAUSTED`, `quota`, `rate limit`) mediante `is_quota_error()`
- Rota automáticamente a la siguiente clave con `rotate_api_key()` y limpia la caché `api_client` de los agentes ADK

### 7. **Aplicación CLI** (`main.py`)

Punto de entrada interactivo por terminal:

- Inicializa todos los agentes y el listener MQTT
- Ofrece 3 modos de operación (`Manual`, `Automático`, `Chat`)

### 8. **App Full Stack: Backend FastAPI + Frontend Astro** (`backend/` y `frontend/`)

Interfaz web en tiempo real para observar cómo entra cada señal MQTT, cómo la procesan los agentes y qué comando sale:

- **Backend (`backend/app.py`)**: API REST + stream **SSE** (`/api/stream` con eventos `snapshot`, `mqtt_in`, `agent_step`, `mqtt_out`, `system`), toggles de `auto_execute` (envía o solo sugiere comandos MQTT) y `use_ai_reasoning` (usa Gemini 3.6 o evaluación determinística), gestión de ubicación (`POST /api/location`), simulador (`POST /api/simulate`), comandos manuales (`POST /api/command`) y chat (`POST /api/chat`). También sirve `frontend/dist` si está compilado.
- **Frontend (`frontend/src/pages/index.astro`)**: Dashboard en Astro con pipeline visual de 4 etapas (`Entrada MQTT` → `Contexto Sensor + Clima` → `Razonamiento IA` → `Salida MQTT`), gráfico SVG en vivo, selector interactivo de ubicación con **Microsoft Azure Maps** (o OpenStreetMap si no se configura `AZURE_MAPS_KEY`), simulador de señales y traza en vivo.

## 📦 Requisitos

### Software

- **Python**: >= 3.13 y gestor **`uv`**
- **Node.js / npm**: >= 22 (para el frontend Astro y el lanzador `npm run dev`)
- **MicroPython**: Para ESP32 (incluido en simulador Wokwi)
- **Dependencias Python**:
  ```
  google-adk >= 0.5.0
  paho-mqtt >= 2.0.0
  python-dotenv >= 1.0.0
  mcp (1.25.0)
  httpx
  nest_asyncio
  fastapi
  uvicorn
  matplotlib >= 3.10.8
  numpy >= 2.4.0
  ```

### Hardware (Opcional - para implementación física)

- ESP32 DevKit C V4
- Sensor DHT22
- Relay 5V (para controlar bomba)
- Bomba de agua 5V/12V
- Cables jumper
- Fuente de alimentación

### Servicios Externos

- **Broker MQTT**: EMQX Cloud Serverless (`af18b151.ala.eu-central-1.emqxsl.com:8883` con TLS/SSL y autenticación por usuario/contraseña)
- **API Gemini**: Clave(s) de API de Google AI Studio
- **Weather API**: **Open-Meteo** (global, gratuito, sin clave) y **National Weather Service** (EE.UU., gratuito, sin clave)
- **Mapas (Opcional)**: Clave de **Microsoft Azure Maps** (`AZURE_MAPS_KEY`); si se omite, usa OpenStreetMap automáticamente


## 🚀 Instalación

### 1. Clonar el repositorio

```bash
git clone <url-del-repositorio>
cd ai_sensors
```

### 2. Instalar dependencias (Python + Frontend Astro)

```bash
# Dependencias Python (crea .venv automáticamente con uv)
uv sync

# Dependencias del frontend Astro
cd frontend && npm install && cd ..
```

### 3. Configurar variables de entorno

Copia el archivo de ejemplo y edítalo:

```bash
cp .env_example .env
```

Edita `.env` con tus claves de Gemini, configuración MQTT y coordenadas iniciales del sensor:

```env
# API Key para Google Gemini (OBLIGATORIO - múltiples claves separadas por coma para rotación automática)
GEMINI_API_KEY=tu_clave_api_1,tu_clave_api_2
GEMINI_MODEL=gemini-3.6-flash

# Configuración MQTT (EMQX Cloud TLS, opcional si usas los valores por defecto)
MQTT_BROKER=af18b151.ala.eu-central-1.emqxsl.com
MQTT_PORT=8883
MQTT_USER=fadena
MQTT_PASS=Junin2005*
MQTT_TLS=true
MQTT_TOPIC_SENSOR=fadena/riego/estado
MQTT_TOPIC_COMMAND=fadena/riego/cmd

# Mapa y Ubicación del Sensor (Azure Maps opcional; si está vacío usa OpenStreetMap)
AZURE_MAPS_KEY=
SENSOR_LAT=-33.6795
SENSOR_LON=-59.6669
SENSOR_LOCATION_NAME=San Pedro, AR
```

> **Nota**: Los valores de `MQTT_BROKER`, `MQTT_USER`, `MQTT_PASS` y `CLIENT_ID` (`fadena_id_riego`) incluidos por defecto corresponden a una instancia compartida de pruebas. Si dos instancias de ESP32 usan el mismo `CLIENT_ID`, el broker desconectará a la anterior; para uso propio, crea tu broker en [EMQX Cloud](https://www.emqx.com/en/cloud) o cambia `CLIENT_ID` y los tópicos.

**Obtener clave de API de Gemini**:
1. Ve a [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Crea una nueva clave de API
3. Cópiala en el archivo `.env`


## ⚙️ Configuración

### Configuración del ESP32

`esp32/main.py` viene preconfigurado con `WIFI_SSID = "Wokwi-GUEST"` para simulación en Wokwi. Si usas hardware físico, edita las credenciales WiFi en `esp32/main.py`:

```python
# Configuración WiFi
WIFI_SSID = "TuRedWiFi"
WIFI_PASSWORD = "TuContraseña"

# Configuración MQTT (debe coincidir con .env)
MQTT_BROKER = "af18b151.ala.eu-central-1.emqxsl.com"
MQTT_PORT   = 8883
MQTT_USER   = "fadena"
MQTT_PASS   = "Junin2005*"
CLIENT_ID   = "fadena_id_riego"
TOPIC_SUB   = b"fadena/riego/cmd"
TOPIC_PUB   = b"fadena/riego/estado"
DHT_PIN     = 15  # Pin GPIO del DHT22
RELAY_PIN   = 2   # Pin GPIO del relay
```

### Configuración de Topics MQTT

Asegúrate de que los topics coincidan en todos los archivos:

| Componente | Topic | Propósito |
|------------|-------|-----------|
| ESP32 | `fadena/riego/estado` | Publica datos de sensores |
| ESP32 | `fadena/riego/cmd` | Recibe comandos |
| MCP Sensor Server | `fadena/riego/estado` | Suscribe a datos |
| MQTT Agent | `fadena/riego/cmd` | Publica comandos |

## 🎮 Ejecución

### Paso 1: Ejecutar el ESP32

#### Opción A: Simulación en Wokwi (Recomendado para pruebas)

1. Ve a [Wokwi.com](https://wokwi.com/)
2. Crea un nuevo proyecto ESP32
3. Copia el contenido de `esp32/main.py` al editor
4. Copia el contenido de `esp32/diagram.json` al archivo `diagram.json`
5. Haz clic en "Start Simulation"

#### Opción B: Hardware físico

1. Instala MicroPython en tu ESP32 (v1.23+ con soporte TLS).
2. La primera vez, sube `.env` (con `WIFI_SSID`, `WIFI_PASSWORD`, credenciales MQTT y `WEBREPL_PASS`) y `esp32/main.py` por USB usando `mpremote` o Thonny.
3. Reinicia el ESP32.

#### Actualizaciones por OTA (Wi-Fi sin cables)

El código `esp32/main.py` soporta dos métodos de actualización remota:

1. **Vía WebREPL (puerto `8266`, método usado en este proyecto)**:
   - Al conectarse al Wi-Fi, el ESP32 habilita WebREPL con la clave `WEBREPL_PASS` del `.env` en flash.
   - Para subir una nueva versión desde tu PC en la misma red Wi-Fi:
     ```bash
     python3 /ruta/a/webrepl_cli.py -p TU_WEBREPL_PASS esp32/main.py 192.168.0.37:/main.py
     ```
   - Luego envía el comando MQTT `reset` al topic `fadena/riego/cmd` (o desde la app web) para reiniciar la placa con el nuevo código.
2. **Vía MQTT + HTTP (`ota:<url>`)**:
   - El backend expone el script actualizado en `GET /api/esp32/main.py`.
   - Enviando `ota:http://<IP-DE-TU-PC>:8000/api/esp32/main.py` al topic `fadena/riego/cmd`, el ESP32 descarga el archivo, valida la sintaxis con `compile()`, lo guarda en `/main.py` y se reinicia automáticamente.

### App Móvil para Celular (`/movil` + Bluetooth BLE)

1. **App Web Móvil (PWA en tiempo real por Wi-Fi)**:
   - Con `npm run dev` o `uvicorn` corriendo en tu PC, abre desde el navegador de tu celular:
     ```text
     http://<IP-DE-TU-PC>:8000/movil
     ```
     *(o `:4321/movil` en modo desarrollo).*
   - Muestra temperatura, humedad, VPD, estado de la bomba, gráfico en vivo, última decisión de Gemini 3.6 y botones táctiles para regar/detener. Se puede instalar en la pantalla de inicio (*Agregar a pantalla de inicio*).
2. **Lectura por Bluetooth BLE**:
   - El ESP32 anuncia el nombre **`ESP32-Riego-IoT`** con el servicio estándar *Environmental Sensing* (`0x181A`, temperatura `0x2A6E` y humedad `0x2A6F`), legible desde el botón BLE de `/movil` (en HTTPS/localhost) o con apps móviles como **nRF Connect**.

> **Importante**: El **CLI (`Paso 2`)** y la **App Full Stack (`Paso 3`)** son modos alternativos. No los ejecutes a la vez sobre los mismos tópicos para evitar que dos orquestadores envíen comandos simultáneos al ESP32.

### Paso 2: Ejecutar el sistema Python (CLI)

```bash
uv run python main.py
```

Verás el menú principal del CLI:

```
+==================================================================+
|         IoT Irrigation Control System - ADK Multi-Agent         |
+==================================================================+

[MENU] Select mode:
   [1] Manual mode - Interactive testing
   [2] Automatic mode - Continuous monitoring
   [3] Chat mode - Talk with AI agent
   [q] Quit

> Enter choice (1-3, q):
```

### Paso 3 (Opcional): Ejecutar la App Full Stack (FastAPI + Astro)

Puedes visualizar en tiempo real cómo entra cada señal MQTT del ESP32, cómo la procesan los agentes (incluyendo el mapa de ubicación, VPD, humedad del suelo y escurrimiento) y qué comando sale hacia `fadena/riego/cmd`:

```bash
# Modo desarrollo Full Stack (inicia FastAPI en :8000 y Astro en :4321 a la vez)
npm run dev
```

Luego abre `http://localhost:4321` en tu navegador.

O compilar y servir todo desde FastAPI (`http://localhost:8000`):
```bash
npm run build
uv run uvicorn backend.app:app --host 0.0.0.0 --port 8000
```


## 🎛️ Modos de Operación

### Modo 1: Manual (Interactivo)

Permite probar manualmente cada función del sistema:

```
[MANUAL] Running in MANUAL mode...
   Available commands:
   [1] Check system status
   [2] Evaluate irrigation need
   [3] Execute irrigation decision
   [4] Send 'regar' command
   [5] Send 'no_regar' command
   [6] Switch to automatic mode
   [q] Quit
```

**Ejemplo de uso**:
```
> Enter command (1-6, q): 1

[STATUS] System Status:
   MQTT Connected: True
   Broker: af18b151.ala.eu-central-1.emqxsl.com:8883
   Temperature: 28.5°C
   Humidity: 45.2%
   Data age: 3.2s
```

### Modo 2: Automático

Monitorea continuamente y toma decisiones cada 10 segundos:

```
[AUTO] Running in AUTOMATIC mode...
   Monitoring sensor data and making irrigation decisions
   Press Ctrl+C to stop

--------------------------------------------------
[CHECK] Time: 14:23:45
   [DATA] Temperature: 28.5°C | Humidity: 45.2%
   [IRRIGATE] IRRIGATION NEEDED:
     - Humidity (45.2%) is below 50.0%
     - Temperature (28.5°C) is above 25.0°C
     - Forecast for San Pedro: Clear (No rain)
     -> Plants need water!
   [OK] Command sent: regar
   [IRRIGATE] Irrigation command sent - ESP32 will start watering
```

### Modo 3: Chat con IA

Interactúa naturalmente con el agente orquestador:

```
[CHAT] Running in CHAT mode with Orchestrator Agent...

You: ¿Cuál es el estado actual del sistema?
Agent: El sistema está funcionando correctamente. La temperatura actual 
es de 28.5°C y la humedad es del 45.2%. Según las condiciones actuales 
y el pronóstico sin lluvia, se recomienda activar el riego.

You: Activa el riego
Agent: Comando de riego enviado exitosamente al ESP32. La bomba se 
activará en breve.
```


## 🔌 ESP32 - Hardware y Simulación

### Diagrama de Conexiones

```
ESP32 DevKit C V4
┌─────────────────────┐
│                     │
│  3V3 ●──────────────┼──── VCC (DHT22)
│                     │
│  GND ●──────────────┼──── GND (DHT22)
│                     │
│  GPIO15 ●───────────┼──── DATA (DHT22)
│                     │
│  GPIO2 ●────────────┼──── IN (Relay/LED)
│                     │
└─────────────────────┘

DHT22 Sensor          Relay Module
┌──────────┐         ┌──────────┐
│   ┌──┐   │         │  ┌────┐  │
│   └──┘   │   GPIO2─┼─►│ IN │  │──── Bomba
│  1 2 3 4 │     3V3─┼─►│ VCC│  │
└──┬─┬─┬─┬─┘     GND─┼─►│ GND│  │
   │ │ │ └─NC        └──────────┘
  VCC│GND
    DATA
```

### Archivo `diagram.json` (Wokwi)

El archivo `esp32/diagram.json` define la simulación en Wokwi:

```json
{
  "version": 1,
  "author": "Diego Racero",
  "editor": "wokwi",
  "parts": [
    {
      "type": "board-esp32-devkit-c-v4",
      "id": "esp",
      "attrs": { "env": "micropython-20231227-v1.22.0" }
    },
    {
      "type": "wokwi-dht22",
      "id": "dht1"
    }
  ],
  "connections": [
    ["dht1:VCC", "esp:3V3", "red"],
    ["dht1:GND", "esp:GND.2", "black"],
    ["dht1:SDA", "esp:15", "green"]
  ]
}
```

**Características**:
- ESP32 con MicroPython v1.22.0
- DHT22 conectado al GPIO 15
- LED integrado (GPIO 2) simula el relay

### Código MicroPython (`esp32/main.py`)

**Funciones principales**:

1. **Conexión WiFi**: Se conecta a la red configurada (`Wokwi-GUEST` por defecto)
2. **Conexión MQTT con TLS**: Se conecta a EMQX Cloud (`8883`) usando autenticación y **SNI** (*Server Name Indication* via `server_hostname`), con limpieza de memoria (`gc.collect()`)
3. **Lectura de sensores**: Lee DHT22 cada 10 segundos
4. **Publicación de datos**: Envía JSON con temperatura, humedad, `client_id` y `irrigation_active` a `fadena/riego/estado`
5. **Recepción de comandos**: Escucha comandos de riego en `fadena/riego/cmd`
6. **Control de relay**: Activa/desactiva GPIO 2 según comando y reconecta automáticamente ante errores `OSError`

**Formato de datos publicados**:
```json
{
  "temp": 28.5,
  "humidity": 45.2,
  "client_id": "fadena_id_riego",
  "irrigation_active": false
}
```

**Comandos aceptados**:
- `regar`: Activa el relay (inicia riego)
- `no_regar`: Desactiva el relay (detiene riego)
- `reset`: Reinicia el ESP32


## 🧠 Lógica de Decisión

### Algoritmo de Decisión

El **Orchestrator Agent** evalúa la necesidad de riego combinando umbrales del sensor, pronóstico de lluvia y guardrails agronómicos/hidrológicos (en `backend/app.py`):

```python
# Guardrails agronómicos y de escurrimiento (bloquean el riego)
if anomaly_detected:                       # temp < -20 o > 70, hum < 0 o > 100
    send_command("no_regar")
elif is_raining_soon:                      # prob. lluvia >= 50% o precip 6h >= 1.0 mm
    send_command("no_regar")
elif irrigation_runoff_risk_pct >= 65.0 or soil_moisture_surface >= 0.38:
    send_command("no_regar")               # riesgo de escurrimiento / suelo saturado
elif (humidity < 50%) and (temperature > 25°C):
    send_command("regar")
else:
    send_command("no_regar")
```

Además, calcula el **VPD** (*Vapor Pressure Deficit* en kPa, con niveles de estrés `bajo`, `moderado > 1.1` y `alto > 1.6`), la **evapotranspiración (ET0)** y el **escurrimiento superficial estimado (`estimated_runoff_mm`)** para las coordenadas elegidas en el mapa, pasándolos a Gemini 3.6 para su razonamiento.

### Umbrales Configurables

| Parámetro | Valor por Defecto | Descripción |
|-----------|-------------------|-------------|
| `HUMIDITY_THRESHOLD` | 50% | Humedad mínima aceptable |
| `TEMPERATURE_THRESHOLD` | 25°C | Temperatura mínima para riego |

Puedes ajustar estos valores desde el **Chat con IA** (pidiéndole al agente que cambie los umbrales) o llamando directamente en Python:
```python
set_irrigation_thresholds(humidity_threshold=45.0, temperature_threshold=28.0)
```

### Flujo de Decisión

```
┌─────────────────────────────────────────────────────────────┐
│                    INICIO DE EVALUACIÓN                     │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Obtener datos sensor │
                  │ + Clima/Suelo (MCP)  │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ ¿Anomalía física o   │
                  │ sin datos?           │
                  └──────────┬───────────┘
                             │
                    ┌────────┴────────┐
                    │                 │
                   YES               NO
                    │                 │
                    │                 ▼
                    │      ┌──────────────────────────┐
                    │      │ ¿Lluvia próxima o riesgo │
                    │      │ escurrimiento >= 65% /   │
                    │      │ suelo >= 0.38 m³/m³?     │
                    │      └──────────┬───────────────┘
                    │                 │
                    │        ┌────────┴────────┐
                    │        │                 │
                    │       YES               NO
                    │        │                 │
                    │        │                 ▼
                    │        │      ┌──────────────────────┐
                    │        │      │ Hum < 50% AND        │
                    │        │      │ Temp > 25°C?         │
                    │        │      └──────────┬───────────┘
                    │        │                 │
                    │        │        ┌────────┴────────┐
                    │        │        │                 │
                    │        │       NO                YES
                    │        │        │                 │
                    ▼        ▼        ▼                 ▼
             ┌──────────────────────────┐    ┌──────────────────┐
             │  Enviar "no_regar"       │    │ Enviar "regar"   │
             │  (Bloqueado / No regar)  │    │ (Activar riego)  │
             └──────────────────────────┘    └──────────────────┘
```


## 📊 Diagramas

### Diagrama de Secuencia - Ciclo Completo

```
ESP32          MQTT Broker      MCP Sensor     Orchestrator    MCP Agent      MQTT Agent
  │                 │              Server          Agent          │              │
  │                 │                │               │            │              │
  │ Leer DHT22      │                │               │            │              │
  ├────────────┐    │                │               │            │              │
  │            │    │                │               │            │              │
  │◄───────────┘    │                │               │            │              │
  │                 │                │               │            │              │
  │ Publish datos   │                │               │            │              │
  ├────────────────►│                │               │            │              │
  │                 │                │               │            │              │
  │                 │ Subscribe      │               │            │              │
  │                 ├───────────────►│               │            │              │
  │                 │                │               │            │              │
  │                 │                │  Almacenar   │            │              │
  │                 │                ├──────────┐   │            │              │
  │                 │                │          │   │            │              │
  │                 │                │◄─────────┘   │            │              │
  │                 │                │               │            │              │
  │                 │                │               │ Evaluar    │              │
  │                 │                │               │ necesidad  │              │
  │                 │                │               ├──────────┐ │              │
  │                 │                │               │          │ │              │
  │                 │                │               │◄─────────┘ │              │
  │                 │                │               │            │              │
  │                 │                │ get_sensor_   │            │              │
  │                 │                │ data()        │            │              │
  │                 │                │◄──────────────┤            │              │
  │                 │                │               │            │              │
  │                 │                │ Retornar datos│            │              │
  │                 │                ├──────────────►│            │              │
  │                 │                │               │            │              │
  │                 │                │               │ Consultar  │              │
  │                 │                │               │ clima      │              │
  │                 │                │               ├───────────►│              │
  │                 │                │               │            │              │
  │                 │                │               │            │ Llamar MCP  │
  │                 │                │               │            │ Weather     │
  │                 │                │               │            ├──────────┐  │
  │                 │                │               │            │          │  │
  │                 │                │               │            │◄─────────┘  │
  │                 │                │               │            │              │
  │                 │                │               │ Forecast   │              │
  │                 │                │               │◄───────────┤              │
  │                 │                │               │            │              │
  │                 │                │               │ Decidir:   │              │
  │                 │                │               │ "regar"    │              │
  │                 │                │               ├──────────┐ │              │
  │                 │                │               │          │ │              │
  │                 │                │               │◄─────────┘ │              │
  │                 │                │               │            │              │
  │                 │                │               │ send_irrigation_command() │
  │                 │                │               ├──────────────────────────►│
  │                 │                │               │            │              │
  │                 │                │               │            │ Publish cmd │
  │                 │◄───────────────────────────────────────────────────────────┤
  │                 │                │               │            │              │
  │ Subscribe cmd   │                │               │            │              │
  │◄────────────────┤                │               │            │              │
  │                 │                │               │            │              │
  │ Activar relay   │                │               │            │              │
  ├──────────┐      │                │               │            │              │
  │          │      │                │               │            │              │
  │◄─────────┘      │                │               │            │              │
  │                 │                │               │            │              │
  │ 💧 RIEGO ACTIVO │                │               │            │              │
  │                 │                │               │            │              │
```


### Diagrama de Flujo de Datos

```
┌─────────────────────────────────────────────────────────────────────┐
│                         FLUJO DE DATOS                              │
└─────────────────────────────────────────────────────────────────────┘

1. CAPTURA DE DATOS
   ┌──────────┐
   │  DHT22   │ ──► Temperatura: 28.5°C
   │  Sensor  │ ──► Humedad: 45.2%
   └────┬─────┘
        │
        ▼
   ┌──────────┐
   │  ESP32   │ ──► JSON: {"temp": 28.5, "humidity": 45.2, ...}
   └────┬─────┘
        │
        ▼

2. TRANSMISIÓN MQTT
   ┌──────────────┐
   │ MQTT Publish │ ──► Topic: "fadena/riego/estado"
   │   (QoS 0)    │ ──► Cifrado TLS (puerto 8883)
   └──────┬───────┘
          │
          ▼

3. RECEPCIÓN Y ALMACENAMIENTO
   ┌────────────────┐
   │ MCP Sensor     │ ──► Almacena en memoria
   │ Server         │ ──► Timestamp de actualización
   │ (Subscribe)    │ ──► Detecta datos obsoletos
   └────────┬───────┘
            │
            ▼

4. ANÁLISIS Y DECISIÓN
   ┌────────────────┐
   │ Orchestrator   │ ──► Lee datos del sensor
   │ Agent          │ ──► Consulta pronóstico
   │ (Gemini 3.6)   │ ──► Aplica lógica de decisión
   └────────┬───────┘     ──► Genera comando
            │
            ▼

5. EJECUCIÓN
   ┌────────────────┐
   │ MQTT Agent     │ ──► Publica comando
   └────────┬───────┘
            │
            ▼
   ┌────────────────┐
   │ MQTT Publish   │ ──► Topic: "fadena/riego/cmd"
   │   (QoS 0)      │ ──► Comando: "regar" o "no_regar"
   └────────┬───────┘
            │
            ▼

6. ACTUACIÓN
   ┌────────────────┐
   │ ESP32          │ ──► Recibe comando
   │ (Subscribe)    │ ──► Activa/desactiva GPIO 2
   └────────┬───────┘
            │
            ▼
   ┌────────────────┐
   │ Relay/Bomba    │ ──► 💧 Riego activado/desactivado
   └────────────────┘
```


### Arquitectura Multi-Agente ADK

```
┌─────────────────────────────────────────────────────────────────────┐
│                    GOOGLE ADK MULTI-AGENT SYSTEM                    │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                         ORCHESTRATOR AGENT                          │
│                        (Gemini 3.6 Flash)                           │
│                                                                     │
│  Rol: Coordinador principal y tomador de decisiones                 │
│                                                                     │
│  Herramientas:                                                      │
│  • evaluate_irrigation_need() / get_sensor_data()                   │
│  • execute_irrigation_decision()                                    │
│  • set_irrigation_thresholds()                                      │
│  • get_system_status()                                              │
│                                                                     │
│  Lógica de Decisión:                                                │
│  IF (Humedad < 50%) AND (Temp > 25°C) AND (Sin lluvia)              │
│     AND (Riesgo escurrimiento < 65%) AND (Suelo < 0.38 m³/m³)       │
│     THEN: Activar riego                                             │
│     ELSE: Mantener apagado                                          │
└───────┬──────────────────────────┬──────────────────────┬───────────┘
        │                          │                      │
        │ Lee sensores             │ Envía comandos       │ Consulta clima
        ▼                          ▼                      ▼
┌──────────────────────┐ ┌─────────────────────┐ ┌─────────────────────┐
│  MCP SENSOR SERVER   │ │     MQTT AGENT      │ │     MCP AGENT       │
│  (No es agente ADK)  │ │ (Gemini 3.6 Flash)  │ │ (Gemini 3.6 Flash)  │
│                      │ │                     │ │                     │
│  • Listener MQTT     │ │ • send_irrigation_  │ │ • get_agronomic_    │
│  • Calcula VPD       │ │   command()         │ │   weather_mcp()     │
│  • Historial (50)    │ │ • get_mqtt_status() │ │ • get_weather_      │
│  • Listeners SSE     │ │                     │ │   forecast_tool()   │
└──────────────────────┘ └─────────────────────┘ └──────────┬──────────┘
                                                            │
                                                            ▼
                                                 ┌─────────────────────┐
                                                 │ EXTERNAL MCP SERVER │
                                                 │ (weather.py)        │
                                                 │ • Open-Meteo global │
                                                 │ • Escurrimiento/ET0 │
                                                 │ • NWS (EE.UU.)      │
                                                 └─────────────────────┘
```

**Características clave**:

1. **Separación de responsabilidades**: Cada agente tiene un rol específico
2. **Comunicación mediante herramientas**: Los agentes se comunican a través de function calls
3. **Modelo unificado**: Todos usan Gemini 3.6 Flash (`GEMINI_MODEL`) con rotación automática de API keys en `GEMINI_API_KEY` si una se agota
4. **Escalabilidad**: Fácil agregar nuevos agentes o herramientas

