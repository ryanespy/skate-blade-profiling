# Overview
Optical scanning and geometric reconstruction of figure-skate blade profiles for precision sharpening.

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
  
  docs/ (requirements and research)
  
  hardware/ (sensor setup and CAD)
  
  experiments/ (test procedures and results)
  
  src/ (future processing code)
  
  tests/ (future validation code)
