import sys
import openzen
import multiprocessing


def initialize_sensor(client, sensor_name):
    """Obtain sensor and return the IMU component."""
    error, sensor = client.obtain_sensor_by_name(sensor_name)  # Change here
    if error != openzen.ZenSensorInitError.NoError:
        return None, None

    imu = sensor.get_any_component_of_type(openzen.component_type_imu)
    if imu is None:
        sensor.release()
        return None, None

    return sensor, imu


def sensor_process(sensor_name, queue):
    """Process to read data from a single sensor and send it via a queue."""
    openzen.set_log_level(openzen.ZenLogLevel.Warning)
    error, client = openzen.make_client()

    if error != openzen.ZenError.NoError:
        print(f"Error initializing OpenZen in process for sensor {sensor_name}")
        return

    sensor, imu = initialize_sensor(client, sensor_name)

    if sensor is None or imu is None:
        print(f"Error obtaining IMU component for sensor {sensor_name}")
        return

    print(f"Process started for sensor {sensor_name}")

    try:
        while True:
            zenEvent = client.wait_for_next_event()
            if zenEvent is None:
                continue

            if zenEvent.event_type == openzen.ZenEventType.ImuData:
                imu_data = zenEvent.data.imu_data
                queue.put({
                    "sensor": sensor_name,
                    "timestamp": imu_data.timestamp,
                    "acceleration": imu_data.a,
                    "gyro": (imu_data.g1, imu_data.g2),
                    "magnetometer": imu_data.b
                })
    except KeyboardInterrupt:
        print(f"Stopping sensor {sensor_name}")

    sensor.release()
    client.close()


if __name__ == "__main__":
    openzen.set_log_level(openzen.ZenLogLevel.Warning)
    error, client = openzen.make_client()

    if error != openzen.ZenError.NoError:
        print("Error initializing OpenZen library")
        sys.exit(1)

    client.list_sensors_async()
    sensor_names = []

    while True:
        zenEvent = client.wait_for_next_event()
        if zenEvent is None:
            continue

        if zenEvent.event_type == openzen.ZenEventType.SensorFound:
            print(f"Found sensor {zenEvent.data.sensor_found.name}")
            sensor_names.append(zenEvent.data.sensor_found.name)  # Extract only name

        if zenEvent.event_type == openzen.ZenEventType.SensorListingProgress:
            if zenEvent.data.sensor_listing_progress.complete > 0:
                break

    print("Sensor Listing complete")

    if len(sensor_names) < 2:
        print("Not enough sensors found. Need at least 2 Bluetooth sensors.")
        sys.exit(1)

    # Create a multiprocessing queue for communication
    queue = multiprocessing.Queue()

    # Start two separate processes for two sensors
    process1 = multiprocessing.Process(target=sensor_process, args=(sensor_names[0], queue))
    process2 = multiprocessing.Process(target=sensor_process, args=(sensor_names[1], queue))

    process1.start()
    process2.start()

    # Main loop to receive and display data
    try:
        while True:
            if not queue.empty():
                data = queue.get()
                print("\n{} Data:".format(data["sensor"]))
                print("Timestamp: {} s".format(data["timestamp"]))
                print("Acceleration: {} g".format(data["acceleration"]))
                print("Gyro: {} deg/s".format(data["gyro"]))
                print("Magnetometer: {} µT".format(data["magnetometer"]))
    except KeyboardInterrupt:
        print("Stopping processes...")

    process1.terminate()
    process2.terminate()
    process1.join()
    process2.join()

    client.close()
    print("OpenZen library closed")
