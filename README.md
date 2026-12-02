# Overview
Optical scanning and geometric reconstruction of figure-skate blade profiles for precision sharpening.

# Running the sharpener
From the repo root, with the Arduino (GRBL) plugged in by USB:

```
python3 ui_server.py --serial /dev/ttyACM0   # Raspberry Pi (a clone Uno may show up as /dev/ttyUSB0)
python ui_server.py --serial COM5            # Windows (use the Arduino's COM port from Device Manager)
```

Then open http://localhost:8000. The first line the server prints must end with `(GRBL on <port>)`, and the screen must not show SIMULATED MACHINE.

- Do not add `--simulate` to run the machine. It replaces the Arduino with a pretend controller and never opens the serial port; it is only for testing the software with nothing plugged in.
- Needs numpy, scipy, pyserial and matplotlib. On the Pi: `sudo apt install python3-numpy python3-scipy python3-serial python3-matplotlib python3-gpiozero`, and the user must be in the `dialout` group (`sudo usermod -aG dialout $USER`, then log in again).
- START PROBING moves the machine straight away (it homes Z, then X). Keep the physical emergency stop within reach.

# Project Objectives
Before concept review we need: 
- Produce light intensity raw data graphs from optical sensors
- Parse raw data into (x, y) coordinate plot
- Determine a light intensity threshold (e.g., 240 candelas - no blade is blocking the sensor)
- Recreate a figure skate's blade curve  

# Initial Accuracy Target 
Target measurement accuracy: ±0.01 mm

# System Architecture
Below is the set-up of the folders in this git, so hopefully we can try to keep our files organize as we test and debug our product. If possible, try to upload files to the according folders.

skate-blade-profiling/

README.md (project overview description)
    
  hardware/ (probing circuit completion code)
  
  experiments/ (probing procedures and software)
  
  src/ (processing code)
  
  tests/ (test cases)
