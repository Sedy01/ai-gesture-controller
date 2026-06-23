const int greenLedPin = 12;
const int redLedPin = 10;
const int blueLedPin = 4;
const int yellowLedPin = 2;

void turnOffAllLeds() {
  digitalWrite(greenLedPin, LOW);
  digitalWrite(redLedPin, LOW);
  digitalWrite(blueLedPin, LOW);
  digitalWrite(yellowLedPin, LOW);
}

void setup() {
  Serial.begin(9600);

  pinMode(greenLedPin, OUTPUT);
  pinMode(redLedPin, OUTPUT);
  pinMode(blueLedPin, OUTPUT);
  pinMode(yellowLedPin, OUTPUT);

  turnOffAllLeds();
}

void loop() {
  if (Serial.available() > 0) {
    char gestureCode = Serial.read();

    if (gestureCode == 'O') {
      turnOffAllLeds();
      digitalWrite(greenLedPin, HIGH);
    }
    else if (gestureCode == 'F') {
      turnOffAllLeds();
      digitalWrite(redLedPin, HIGH);
    }
    else if (gestureCode == 'C') {
      turnOffAllLeds();
      digitalWrite(blueLedPin, HIGH);
    }
    else if (gestureCode == 'H') {
      turnOffAllLeds();
      digitalWrite(yellowLedPin, HIGH);
    }
    else if (gestureCode == 'N') {
      turnOffAllLeds();
    }
  }
}