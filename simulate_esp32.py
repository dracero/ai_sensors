
import time
import json
import paho.mqtt.client as mqtt

# Configuration
BROKER = "af18b151.ala.eu-central-1.emqxsl.com"
PORT = 8883
MQTT_USER = "fadena"
MQTT_PASS = "Junin2005*"
TOPIC = "fadena/riego/estado"

def publish_data():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="fadena_id_riego_sim")
    client.username_pw_set(MQTT_USER, MQTT_PASS)
    client.tls_set()
    print(f"Connecting to {BROKER}:{PORT}...")
    try:
        client.connect(BROKER, PORT, 60)
        client.loop_start()
        
        while True:
            # Simulate data: Temp 28°C (high), Humidity 45% (low) -> Should trigger irrigation
            payload = {
                "temp": 28.5,
                "humidity": 45.0,
                "client_id": "fadena_id_riego",
                "irrigation_active": False
            }
            msg = json.dumps(payload)
            print(f"Publishing: {msg}")
            client.publish(TOPIC, msg, qos=0)
            time.sleep(10)
            
    except Exception as e:
        print(f"Error: {e}")
    finally:
        client.loop_stop()
        client.disconnect()

if __name__ == "__main__":
    publish_data()
