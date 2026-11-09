
import serial
import time


def read_response(arduino, command, timeout=15):
    """Wait for an acknowledgment from GRBL."""
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        response = arduino.readline().decode(
            errors="replace"
        ).strip()

        if not response:
            continue

        print(f"  GRBL: {response}")

        if response == "ok":
            return

        if response.startswith(("error:", "ALARM:")):
            raise RuntimeError(
                f"GRBL failed on {command}: {response}"
            )

        if response.startswith("Grbl "):
            raise RuntimeError(
                "GRBL reset unexpectedly during communication"
            )

    raise TimeoutError(
        f"No acknowledgment for: {command}"
    )


def get_status(arduino, timeout=3):
    """Request the current GRBL machine state."""
    arduino.write(b"?")
    arduino.flush()

    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        response = arduino.readline().decode(
            errors="replace"
        ).strip()

        if response:
            print(f"  STATUS: {response}")

        if response.startswith("<") and response.endswith(">"):
            return response[1:-1].split("|")[0]

        if response.startswith("ALARM:"):
            raise RuntimeError(response)

    raise TimeoutError("No GRBL status response")


def send_gcode(filename, port="COM5", baud=115200,
               test_connection_only=False):

    with serial.Serial(port, baud, timeout=0.5) as arduino:
        print(f"Connected to {port}")

        # Opening USB serial normally resets the Uno.
        time.sleep(2)
        arduino.reset_input_buffer()

        # Verify GRBL is installed and responding.
        print("\nChecking GRBL...")
        arduino.write(b"$I\n")
        arduino.flush()
        read_response(arduino, "$I", timeout=5)

        state = get_status(arduino)
        print(f"Machine state: {state}")

        if state != "Idle":
            raise RuntimeError(
                f"GRBL is {state}, expected Idle. "
                "Resolve this before sending motion."
            )

        if test_connection_only:
            print("\nCommunication test successful!")
            return

        # Send the actual generated G-code file.
        print(f"\nSending {filename}")

        with open(filename, "r") as file:
            for line_number, line in enumerate(file, start=1):
                command = line.strip()

                if not command or command.startswith((";", "(")):
                    continue

                print(f"[{line_number}] Sending: {command}")

                arduino.write((command + "\n").encode())
                arduino.flush()

                read_response(arduino, command)

        print("\nAll commands acknowledged.")
        print("Waiting for motion to finish...")

        deadline = time.monotonic() + 120

        while time.monotonic() < deadline:
            state = get_status(arduino)

            if state == "Idle":
                print("\nMotion complete!")
                return

            if state in ("Alarm", "Hold", "Door", "Sleep"):
                raise RuntimeError(
                    f"Machine stopped in state: {state}"
                )

            time.sleep(0.25)

        raise TimeoutError(
            "Motion completion not confirmed. "
            "Check controller state before proceeding."
        )

