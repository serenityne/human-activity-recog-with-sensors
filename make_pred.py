# predict_final_correct_openzen.py
import torch
import torch.nn as nn
import numpy as np
import joblib
import time
from collections import deque
import sys
import openzen
import traceback

# --- Configuration ---
TIME_STEPS = 150
SCALER_FILENAME = "robust_scaler.joblib"
LABEL_ENCODER_FILENAME = "robust_label_encoder.joblib"
MODEL_WEIGHTS_FILENAME = "robust_model_weights.pth"
LIST_TIMEOUT_S = 15

# --- Parameters for Logic ---
CONFIDENCE_THRESHOLD = 0.80
SMOOTHING_WINDOW_SIZE = 5
HEARTBEAT_INTERVAL_S = 1.0
IDLE_MOVEMENT_THRESHOLD = 10.0

# --- Model Definition ---
class CNN_LSTM_Model(nn.Module):

    def __init__(self, input_features, num_classes):
        super(CNN_LSTM_Model, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_features, out_channels=64, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(64); self.relu = nn.ReLU(); self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.lstm = nn.LSTM(input_size=64, hidden_size=32, num_layers=2, batch_first=True, dropout=0.4)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1); x = self.conv1(x); x = self.bn1(x); x = self.relu(x); x = self.pool1(x)
        x = x.permute(0, 2, 1); lstm_out, _ = self.lstm(x); out = self.fc(lstm_out[:, -1, :]); return out

# --- Load ML Artifacts ---
print("Loading model and preprocessing objects...")
scaler = joblib.load(SCALER_FILENAME)
label_encoder = joblib.load(LABEL_ENCODER_FILENAME)
num_features = scaler.n_features_in_
num_classes = len(label_encoder.classes_)
model = CNN_LSTM_Model(num_features, num_classes)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.load_state_dict(torch.load(MODEL_WEIGHTS_FILENAME, map_location=device))
model.to(device)
model.eval()
print("ML artifacts loaded successfully.")


# --- OpenZen Sensor Setup (Your original, trusted implementation - UNTOUCHED) ---
print("\n--- Initializing OpenZen ---")
openzen.set_log_level(openzen.ZenLogLevel.Warning)
error, client = openzen.make_client()
if not error == openzen.ZenError.NoError:
    print (f"Error while initializing OpenZen library: {error}")
    sys.exit(1)
print("OpenZen client created.")

print("Starting sensor listing...")
error = client.list_sensors_async()
if not error == openzen.ZenError.NoError:
    client.close()
    print(f"Error starting sensor listing: {error}")
    sys.exit(1)

sensor_desc_connect = None
t_start_list = time.time()
listing_complete = False

print(f"Waiting up to {LIST_TIMEOUT_S} seconds for sensor listing...")
while time.time() - t_start_list < LIST_TIMEOUT_S:
    zenEvent = client.wait_for_next_event()
    if not zenEvent: continue

    if zenEvent.event_type == openzen.ZenEventType.SensorFound:
        found_sensor = zenEvent.data.sensor_found
        print(f"Found sensor: {found_sensor.name} on IOType: {found_sensor.io_type} "
              f"(Identifier: {found_sensor.identifier}, Baudrate: {found_sensor.baud_rate})")
        if sensor_desc_connect is None:
            print(f"--> Selecting this sensor: {found_sensor.name}")
            sensor_desc_connect = found_sensor

    elif zenEvent.event_type == openzen.ZenEventType.SensorListingProgress:
        lst_data = zenEvent.data.sensor_listing_progress
        print (f"Sensor listing progress: {lst_data.progress * 100:.1f} %")
        if lst_data.complete > 0:
            print("Sensor listing process complete.")
            listing_complete = True
            break

if not listing_complete and sensor_desc_connect is None:
     print(f"Sensor listing timed out after {LIST_TIMEOUT_S} seconds or did not find any sensors.")
elif listing_complete and sensor_desc_connect is None:
     print("Sensor listing completed, but no sensors were found.")

if sensor_desc_connect is None:
    print("No sensor selected or found. Exiting.")
    client.close()
    sys.exit(1)

print(f"\nAttempting to connect to: {sensor_desc_connect.name} ({sensor_desc_connect.identifier})...")
error, sensor = client.obtain_sensor(sensor_desc_connect)
if not error == openzen.ZenSensorInitError.NoError:
    print (f"Error connecting to sensor: {error}")
    client.close()
    sys.exit(1)
print ("Connected successfully!")

print("Obtaining IMU component...")
imu = sensor.get_any_component_of_type(openzen.component_type_imu)
if imu is None:
    print ("Error: No IMU component found on the connected sensor.")
    sensor.release()
    client.close()
    sys.exit(1)
print("IMU component obtained successfully.")

# --- Continuous Prediction Setup ---
ml_data_buffer = deque(maxlen=TIME_STEPS)
idle_check_buffer = deque(maxlen=TIME_STEPS)
high_confidence_predictions = deque(maxlen=SMOOTHING_WINDOW_SIZE)
last_final_state = "Initializing"
last_print_time = time.time()

print(f"\n--- Starting Simplified Prediction Loop ---")
print(f"Buffer filling required: {TIME_STEPS} samples...")
print("Press Ctrl+C to stop.")

# --- Prediction Loop ---
try:
    while True:
        zenEvent = client.wait_for_next_event()
        if not zenEvent: continue

        if zenEvent.event_type == openzen.ZenEventType.ImuData and \
           zenEvent.sensor == imu.sensor and \
           zenEvent.component.handle == imu.component.handle:

            # ### ONLY THIS LOGIC BLOCK HAS BEEN CHANGED ###
            imu_data = zenEvent.data.imu_data
            
            ml_new_sample = np.array([imu_data.g1[0], imu_data.g1[1], imu_data.r[0],
                                      imu_data.r[1], imu_data.a[0], imu_data.a[1]], dtype=np.float64)
            ml_data_buffer.append(ml_new_sample)
            
            gyro_mag = np.sqrt(imu_data.g1[0]**2 + imu_data.g1[1]**2 + imu_data.g1[2]**2)
            idle_check_buffer.append(gyro_mag)
            
            if len(ml_data_buffer) < TIME_STEPS:
                if len(ml_data_buffer) % 25 == 0:
                    print(f"Buffer filling: {len(ml_data_buffer)}/{TIME_STEPS}...")
                continue

            # 1. Get the smoothed ML prediction first.
            ml_prediction = ""
            current_sequence = np.array(ml_data_buffer, dtype=np.float64)
            scaled_sequence = scaler.transform(current_sequence)
            input_tensor = torch.tensor(scaled_sequence, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted_index = torch.max(probabilities, 1)
            
            if confidence.item() >= CONFIDENCE_THRESHOLD:
                high_conf_label = label_encoder.inverse_transform([predicted_index.item()])[0]
                high_confidence_predictions.append(high_conf_label)
            
            if len(high_confidence_predictions) > 0:
                ml_prediction = max(set(high_confidence_predictions), key=high_confidence_predictions.count)
            else:
                ml_prediction = last_final_state

            # 2. Determine the final state based on the new, simple rules.
            # final_state = ""
            # movement_std_dev = np.std(idle_check_buffer)

            # if ml_prediction == "Bending":
            #     final_state = "Bending"
            # elif ml_prediction == "Walking":
            #     if movement_std_dev < IDLE_MOVEMENT_THRESHOLD:
            #         final_state = "Idle"
            #     else:
            #         final_state = "Walking"
            # else:
            #     final_state = ml_prediction

            # 2. Determine the final state with improved transition logic.
            movement_std_dev = np.std(idle_check_buffer)
            proposed_state = ""
            if ml_prediction == "Walking" and movement_std_dev < IDLE_MOVEMENT_THRESHOLD:
                proposed_state = "Idle"
            else:
                proposed_state = ml_prediction

            if last_final_state == "Bending" and proposed_state == "Idle":
                final_state = "Bending"  
            else:
                final_state = proposed_state
            
            # 3. Output Logic
            time_since_last_print = time.time() - last_print_time
            if final_state != last_final_state or time_since_last_print > HEARTBEAT_INTERVAL_S:
                if final_state != last_final_state:
                    print(f"STATE CHANGE -> {final_state.upper()} (Movement: {movement_std_dev:.2f})", flush=True)
                else:
                    print(f"Heartbeat: Still {final_state} (Movement: {movement_std_dev:.2f})", flush=True)
                
                last_final_state = final_state
                last_print_time = time.time()

        elif zenEvent.event_type == openzen.ZenEventType.ComponentStateChanged:
            comp_event = zenEvent.data.component_state_changed
            print(f"Component State Changed: Sensor='{zenEvent.sensor.descriptor.name}', "
                  f"Component={comp_event.component.type}, State={comp_event.state}, "
                  f"StateStr='{comp_event.stateStr}'", flush=True)

        elif zenEvent.event_type == openzen.ZenEventType.SensorDisconnected:
            disconnect_event = zenEvent.data.sensor_disconnected
            print(f"\nError: Sensor '{disconnect_event.name}' disconnected!")
            break

except KeyboardInterrupt:
    print("\n--- Prediction loop interrupted by user (Ctrl+C) ---")
except Exception as e:
    print(f"\n--- An unexpected error occurred during the prediction loop ---")
    traceback.print_exc()
finally:
    # --- Cleanup ---
    print("\nCleaning up resources...")
    if 'sensor' in locals() and sensor is not None:
        sensor.release()
    if 'client' in locals() and client is not None:
        client.close()
    print("Cleanup complete. Exiting.")