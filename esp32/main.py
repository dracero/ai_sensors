"""
ESP32 + DHT22 - Sistema de riego IoT para Wokwi (EMQX Cloud TLS).
"""

import network
import time
import gc
import ssl
from machine import Pin
import dht
import ujson
from umqtt.simple import MQTTClient

# ============================================================================
# CONFIGURATION (Reads .env on physical ESP32 if present; falls back to Wokwi)
# ============================================================================
def _load_device_env(path=".env"):
    env = {}
    try:
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip()
                if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                    v = v[1:-1]
                env[k] = v
    except OSError:
        pass
    return env


_dev_env = _load_device_env()

WIFI_SSID     = _dev_env.get("WIFI_SSID", "Wokwi-GUEST")
WIFI_PASSWORD = _dev_env.get("WIFI_PASSWORD", "")

MQTT_BROKER  = _dev_env.get("MQTT_BROKER", "af18b151.ala.eu-central-1.emqxsl.com")
MQTT_PORT    = int(_dev_env.get("MQTT_PORT", "8883"))
MQTT_USER    = _dev_env.get("MQTT_USER", "fadena")
MQTT_PASS    = _dev_env.get("MQTT_PASS", "Junin2005*")
CLIENT_ID    = _dev_env.get("CLIENT_ID", "fadena_id_riego")
WEBREPL_PASS = _dev_env.get("WEBREPL_PASS", "")

TOPIC_SUB = b"fadena/riego/cmd"
TOPIC_PUB = b"fadena/riego/estado"
DHT_PIN   = 15
RELAY_PIN = 2
BLE_NAME  = "ESP32-Riego-IoT"

# ============================================================================
# SETUP
# ============================================================================
led = Pin(RELAY_PIN, Pin.OUT)
led.value(0)

irrigation_active = False
_ble = None
_ble_temp_handle = None
_ble_hum_handle = None
_ota_started = False


def start_webrepl():
    """Start WebREPL for OTA file uploads on port 8266 when WEBREPL_PASS is set."""
    global _ota_started
    if _ota_started or not WEBREPL_PASS:
        return
    try:
        import webrepl
        webrepl.start(password=WEBREPL_PASS)
        _ota_started = True
        print("OTA (WebREPL) enabled on port 8266")
    except Exception as e:
        print(f"OTA (WebREPL) failed to start: {e}")


def start_ble():
    """Start BLE advertising + Environmental Sensing GATT service (temp & humidity)."""
    global _ble, _ble_temp_handle, _ble_hum_handle
    try:
        import ubluetooth
        _ble = ubluetooth.BLE()
        _ble.active(True)
        env_service = (
            ubluetooth.UUID(0x181A),
            (
                (ubluetooth.UUID(0x2A6E), ubluetooth.FLAG_READ | ubluetooth.FLAG_NOTIFY),
                (ubluetooth.UUID(0x2A6F), ubluetooth.FLAG_READ | ubluetooth.FLAG_NOTIFY),
            ),
        )
        ((_ble_temp_handle, _ble_hum_handle),) = _ble.gatts_register_services((env_service,))
        name_bytes = BLE_NAME.encode("utf-8")
        adv_data = bytearray(b"\x02\x01\x06") + bytearray([len(name_bytes) + 1, 0x09]) + name_bytes
        _ble.gap_advertise(500000, adv_data=adv_data)
        print(f"BLE advertising + GATT (0x181A) active as: {BLE_NAME}")
    except Exception as e:
        print(f"BLE not available: {e}")


def update_ble_readings(temp, hum):
    """Update BLE GATT Environmental Sensing characteristics (0.01 units)."""
    if _ble is None or _ble_temp_handle is None or _ble_hum_handle is None:
        return
    try:
        import struct
        _ble.gatts_write(_ble_temp_handle, struct.pack("<h", int(round(temp * 100))))
        _ble.gatts_write(_ble_hum_handle, struct.pack("<H", int(round(hum * 100))))
    except Exception:
        pass


def perform_ota(url):
    """Download new main.py over HTTP, validate syntax, save, and reset."""
    print(f"Starting OTA update from: {url}")
    try:
        import urequests
        import machine
        gc.collect()
        resp = urequests.get(url)
        if resp.status_code != 200:
            print(f"OTA HTTP error: {resp.status_code}")
            resp.close()
            return
        code = resp.text
        resp.close()
        compile(code, "main.py", "exec")
        with open("main.py", "w") as f:
            f.write(code)
        print("OTA update saved! Resetting ESP32...")
        time.sleep(1)
        machine.reset()
    except Exception as e:
        print(f"OTA failed: {e}")


def connect_wifi():
    """Connect to WiFi network."""
    print("Connecting to Wi-Fi...", end="")
    sta_if = network.WLAN(network.STA_IF)
    sta_if.active(True)
    sta_if.connect(WIFI_SSID, WIFI_PASSWORD)

    timeout = 100
    while not sta_if.isconnected() and timeout > 0:
        print(".", end="")
        time.sleep(0.1)
        timeout -= 1

    if sta_if.isconnected():
        print(" Connected!")
        print("Network config:", sta_if.ifconfig())
        return True
    else:
        print(" Failed to connect!")
        return False


def sub_cb(topic, msg):
    """Callback for received MQTT messages ('regar', 'no_regar', 'reset', 'ota:<url>')."""
    global irrigation_active

    print(f"Received: topic={topic}, msg={msg}")

    if topic == TOPIC_SUB:
        if msg == b'reset':
            print('Resetting ESP32...')
            import machine
            machine.reset()

        elif msg.startswith(b'ota:'):
            url = msg[4:].decode('utf-8').strip()
            perform_ota(url)

        elif msg == b'regar':
            print('IRRIGATION STARTED!')
            led.value(1)
            irrigation_active = True

        elif msg == b'no_regar':
            print('IRRIGATION STOPPED')
            led.value(0)
            irrigation_active = False

        else:
            print(f'Unknown command: {msg}')


def connect_mqtt():
    """Connect to EMQX Cloud MQTT broker with TLS (SNI) and clean up on failure."""
    gc.collect()
    print(f"Connecting to MQTT Broker (Free RAM: {gc.mem_free()} B)...", end="")

    ssl_params = {
        "server_hostname": MQTT_BROKER,
        "cert_reqs": ssl.CERT_NONE,
    }

    client = MQTTClient(
        CLIENT_ID,
        MQTT_BROKER,
        port=MQTT_PORT,
        user=MQTT_USER,
        password=MQTT_PASS,
        keepalive=60,
        ssl=True,
        ssl_params=ssl_params
    )
    client.set_callback(sub_cb)

    try:
        client.connect()
        client.subscribe(TOPIC_SUB, qos=0)
        print(" Connected!")
        print(f"Subscribed to: {TOPIC_SUB}")
        return client
    except Exception as e:
        print(f" Failed: {e}")
        try:
            if client.sock:
                client.sock.close()
        except Exception:
            pass
        del client
        gc.collect()
        return None


def main():
    """Main application loop."""
    global irrigation_active

    start_ble()

    while not connect_wifi():
        print("WiFi connection failed. Retrying in 5 seconds...")
        time.sleep(5)

    start_webrepl()

    client = None
    while client is None:
        client = connect_mqtt()
        if client is None:
            print("MQTT connection failed. Retrying in 5 seconds...")
            time.sleep(5)

    sensor = dht.DHT22(Pin(DHT_PIN))

    print("\n" + "="*50)
    print("ESP32 IoT Irrigation System Ready!")
    print("="*50)
    print(f"Broker        : {MQTT_BROKER}:{MQTT_PORT}")
    print(f"Publishing to : {TOPIC_PUB}")
    print(f"Listening on  : {TOPIC_SUB}")
    print("Commands: 'regar', 'no_regar', 'reset'")
    print("="*50 + "\n")

    last_publish     = 0
    publish_interval = 10

    while True:
        try:
            if client is None:
                client = connect_mqtt()
                if client is None:
                    print("MQTT reconnect failed. Retrying in 5 seconds...")
                    time.sleep(5)
                    continue

            client.check_msg()

            current_time = time.time()

            if current_time - last_publish >= publish_interval:
                try:
                    sensor.measure()
                    temp = sensor.temperature()
                    hum  = sensor.humidity()
                except OSError as dht_err:
                    print(f"DHT22 read error: {dht_err}")
                    last_publish = current_time
                    time.sleep(0.1)
                    continue

                msg = ujson.dumps({
                    "temp"             : temp,
                    "humidity"         : hum,
                    "client_id"        : CLIENT_ID,
                    "irrigation_active": irrigation_active
                })

                irrigation_status = "ACTIVE" if irrigation_active else "OFF"
                print(f"Temp: {temp}C | Humidity: {hum}% | Irrigation: {irrigation_status}")
                update_ble_readings(temp, hum)

                client.publish(TOPIC_PUB, msg, qos=0)
                last_publish = current_time

            time.sleep(0.1)

        except OSError as e:
            print(f"MQTT Error: {e}")
            print("Attempting to reconnect...")
            try:
                if client and client.sock:
                    client.sock.close()
            except Exception:
                pass
            client = None
            gc.collect()
            time.sleep(5)


if __name__ == "__main__":
    main()
