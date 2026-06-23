# AI Gesture Controller

A webcam-based gesture controller that uses hand tracking to control browser navigation and CAD-style mouse movement. The project uses Python, OpenCV, MediaPipe, PyAutoGUI, and optional Arduino LED feedback.

## Overview

This project turns a laptop camera into a gesture-based computer controller.

The Python app detects hand landmarks in real time, classifies hand gestures, smooths gesture output, and maps the result to computer actions. An Arduino can optionally be connected over serial to show the current gesture state using LEDs.

## Features

- Real-time webcam hand tracking
- Gesture classification for open palm, fist, pinch, partial hand, and no hand
- Gesture smoothing to reduce flickering
- Browser mode for tab switching and clicking
- CAD mode for cursor movement and click-and-drag control
- Optional Arduino LED feedback
- Configurable camera index
- Can run with or without Arduino

## Tech Stack

- Python
- OpenCV
- MediaPipe
- PyAutoGUI
- PySerial
- Arduino

## Project Structure

    ai-gesture-controller/
    |
    ├── python/
    │   └── main.py
    |
    ├── arduino/
    │   └── led_feedback/
    │       └── led_feedback.ino
    |
    ├── models/
    │   └── hand_landmarker.task
    |
    ├── docs/
    ├── demo/
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Hardware

Arduino feedback is optional. The Python app can run without the Arduino.

Optional Arduino setup:

- Arduino Uno, Nano, or compatible board
- 4 LEDs
- 4 resistors, usually 220 ohm or 330 ohm
- Breadboard
- Jumper wires

LED mapping:

    Open palm    -> green LED
    Fist         -> red LED
    Pinch        -> blue LED
    Partial hand -> yellow LED
    No hand      -> LEDs off

Arduino pins:

    Green LED  -> pin 12
    Red LED    -> pin 10
    Blue LED   -> pin 4
    Yellow LED -> pin 2

## Setup

Create and activate a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

The required Python packages are:

    opencv-python
    mediapipe
    pyserial
    pyautogui

## MediaPipe Model

This project expects the hand landmarker model at:

    models/hand_landmarker.task

Download it with:

    mkdir -p models
    wget -O models/hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

## Running the Project

Run without Arduino:

    python python/main.py --no-arduino

Run with Arduino on Linux:

    python python/main.py --arduino-port /dev/ttyACM0

Run with Arduino on Windows:

    python python/main.py --arduino-port COM3

Use a different camera index:

    python python/main.py --camera 1 --no-arduino

Use both a different camera and Arduino:

    python python/main.py --camera 1 --arduino-port /dev/ttyACM0

## Controls

Keyboard controls:

    m -> switch between Browser mode and CAD mode
    q -> quit

Browser mode:

    Open palm + swipe left  -> previous tab
    Open palm + swipe right -> next tab
    Pinch                   -> mouse click
    Fist                    -> pause controls
    Open palm               -> resume controls

CAD mode:

    Open palm + hand movement -> move cursor
    Pinch + hand movement     -> click and drag
    Fist                      -> stop movement / pause
    Partial hand              -> stop movement
    No hand                   -> stop movement

## Notes

The app uses relative cursor movement in CAD mode. This means the hand can leave the camera frame and re-enter without teleporting the cursor. This makes the control feel more like lifting and repositioning a mouse.

The Arduino is optional. If no Arduino is connected, the app can still run normally with:

    python python/main.py --no-arduino

## Limitations

- Hand tracking works best with good lighting.
- Fast hand motion can reduce tracking accuracy.
- Browser swipe sensitivity may need tuning depending on the camera and lighting.
- CAD controls are general mouse controls, not tied to one specific CAD program.
- Arduino port names differ by operating system.
- The app currently uses command-line arguments instead of a settings menu.

## Status

Working prototype with real-time hand tracking, browser gestures, CAD-style mouse control, and optional Arduino LED feedback.
