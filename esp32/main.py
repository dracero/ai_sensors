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
# CONFIGURATION (EMQX Cloud Serverless / Wokwi)
# ============================================================================
WIFI_SSID     = "Wokwi-GUEST"
WIFI_PASSWORD = ""

MQTT_BROKER = "af18b151.ala.eu-central-1.emqxsl.com"
MQTT_PORT   = 8883
MQTT_USER   = "fadena"
MQTT_PASS   = "Junin2005*"
CLIENT_ID   = "fadena_id_riego"

TOPIC_SUB = b"fadena/riego/cmd"
TOPIC_PUB = b"fadena/riego/estado"
DHT_PIN   = 15
RELAY_PIN = 2

# ============================================================================
# SETUP
# ============================================================================
led = Pin(RELAY_PIN, Pin.OUT)
led.value(0)

irrigation_active = False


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
    """Callback for received MQTT messages ('regar', 'no_regar', 'reset')."""
    global irrigation_active

    print(f"Received: topic={topic}, msg={msg}")

    if topic == TOPIC_SUB:
        if msg == b'reset':
            print('Resetting ESP32...')
            import machine
            machine.reset()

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

    while not connect_wifi():
        print("WiFi connection failed. Retrying in 5 seconds...")
        time.sleep(5)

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
