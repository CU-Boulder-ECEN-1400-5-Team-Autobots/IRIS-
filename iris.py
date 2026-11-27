# IRIS: a chest-worn vision aid for the Raspberry Pi 5.
# Three keys: identify what the camera sees, read any text it sees, and say how far
# away the thing in front is. Hold identify and distance together to hear the battery level,
# read and distance together for louder, and identify and read together for quieter.
# Every answer is spoken through the speaker. Press a key while IRIS talks to stop it.
# For testing you can also type a letter and press Enter: i, r, d, b, + or -. q quits.
# After SLEEP_AFTER seconds with no choice, the camera sleeps to save battery.
# Run it by hand:  python iris.py      (iris.service starts it at power-on instead)

import select
import signal
import socket
import subprocess
import sys
import time
import wave

import cv2
from gpiozero import Button
from libcamera import controls
from picamera2 import Picamera2
from piper import PiperVoice, SynthesisConfig
from rapidocr import RapidOCR
from smbus2 import SMBus, i2c_msg
from ultralytics import YOLO


# ---------------- settings you can change ----------------

MODEL_FOLDER = "yoloe-26s-seg_ncnn_model"   # made by make_model.py, with your word list inside
VOICE_FILE = "en_US-lessac-medium.onnx"     # the voice; its .onnx.json file must sit beside it
AUDIO_DEVICE = "sysdefault:CARD=MAX98357A"  # the amplifier; aplay -L lists the other outputs
VOLUMES = [0.25, 0.5, 0.75, 1.0, 1.5]       # the volume steps, quietest first; above 1.0 is louder but distorts
START_STEP = 4                              # the step IRIS starts at each time: 4 is 1.0, full loudness
IDENTIFY_PIN = 17                           # GPIO numbers of the three keys (physical pins 11, 13, 15)
READ_PIN = 27
DISTANCE_PIN = 22
SENSOR_ADDRESS = 0x70                       # the MB1232 distance sensor's I2C address
USE_FEET = True                             # True: say distances in feet and inches; False: in metres
MIN_CONFIDENCE = 0.30                       # ignore objects the detector is less sure of (0 to 1)
MIN_TEXT_SCORE = 0.70                       # ignore text the reader is less sure of (0 to 1)
MAX_SPOKEN = 5                              # the most groups of objects named in one answer
PLURALS = {"person": "people", "stairs": "stairs", "foot": "feet"}   # words that don't just add s or es
PHOTO_SIZE = (1920, 1080)                   # photo width and height, in pixels
PHOTO_WAIT = 5                              # seconds to wait for a photo before giving up
SLEEP_AFTER = 60                            # seconds with no choice before the camera sleeps
LOW_BATTERY = 15                            # say "Battery low" when the battery drops below this percent
BATTERY_CHECK_EVERY = 60                    # seconds between battery checks
LETTERS = {"i": "identify", "r": "read", "d": "distance", "b": "battery",   # typed letters
           "+": "louder", "-": "quieter", "q": "quit"}


# ---------------- the jobs ----------------

# Start the camera and keep it focusing.
def start_camera():
    camera.start()
    if "AfMode" in camera.camera_controls:          # only cameras that can focus themselves
        camera.set_controls({"AfMode": controls.AfModeEnum.Continuous})


# Take a photo, waking the camera first if it is asleep.
# Gives back None if no photo comes within PHOTO_WAIT seconds, for example
# because the camera cable is loose.
def take_photo():
    global camera_on                                # change the camera_on made at start-up
    if not camera_on:
        start_camera()
        time.sleep(2)                               # let brightness and colour settle
        camera_on = True
    try:
        return camera.capture_array(wait=PHOTO_WAIT)    # a grid of numbers
    except TimeoutError:
        camera.cancel_all_and_flush()               # forget the photo we asked for
        camera.stop()                               # the next photo starts the camera afresh
        camera_on = False
        return None


# Write a sentence as speech into a WAV sound file, at the volume step IRIS is on.
def make_sound(text, file_name):
    volume = VOLUMES[volume_step - 1]               # steps count from 1, lists from 0
    sound_file = wave.open(file_name, "wb")
    voice.synthesize_wav(text, sound_file, syn_config=SynthesisConfig(volume=volume))
    sound_file.close()


# Start playing a WAV file and carry on at once. Gives back the player, to wait for later.
def play(file_name):
    return subprocess.Popen(["aplay", "-q", "-D", AUDIO_DEVICE, file_name])


# Give back the name of the key held down right now, or None if no key is down.
def pressed_key():
    if identify_key.is_pressed:
        return "identify"
    if read_key.is_pressed:
        return "read"
    if distance_key.is_pressed:
        return "distance"
    return None


# Print a sentence and say it out loud, then wait until it has been said.
# A new key press stops it early, so you can skip a long answer. A key that was
# already down when it started doesn't count, so holding a key still repeats its job.
def speak(text):
    print("SAY:", text)
    was_down = pressed_key() is not None            # True if a key is down already
    make_sound(text, "say.wav")
    player = play("say.wav")
    while player.poll() is None:                    # None means it is still playing
        is_down = pressed_key() is not None
        if is_down and not was_down:                # a key went down just now
            player.terminate()                      # stop the sound
            print("(stopped by a key)")
            break
        was_down = is_down
        time.sleep(0.02)                            # check the keys 50 times a second
    player.wait()                                   # let the player finish closing


# Give the plural of a word: door becomes doors, bus becomes buses, person becomes people.
def plural(name):
    if name in PLURALS:
        return PLURALS[name]
    if name.endswith(("s", "x", "ch", "sh")):
        return name + "es"
    return name + "s"


# Say a number and a word, such as "1 foot" or "3 feet".
def amount(number, word):
    if number == 1:
        return "1 " + word
    return str(number) + " " + plural(word)


# Turn a photo into a sentence such as "2 people ahead, door on your left."
# Things with the same name in the same place are counted together, and the
# group with the biggest thing comes first, because big usually means close.
def identify(photo):
    result = detector.predict(photo, conf=MIN_CONFIDENCE, verbose=False)[0]
    width = photo.shape[1]                          # shape is (height, width, colours)
    counts = {}                                     # how many there are in each group
    biggest = {}                                    # the size of the biggest one in each group
    for box in result.boxes:
        name = result.names[int(box.cls)]           # the box's word, such as "bus"
        middle, _, box_width, box_height = box.xywh[0].tolist()   # _ is a number we don't need
        if middle < width / 3:
            place = "on your left"
        elif middle > width * 2 / 3:
            place = "on your right"
        else:
            place = "ahead"
        group = (name, place)                       # such as ("person", "ahead")
        size = box_width * box_height               # the box's area, in pixels
        if group in counts:
            counts[group] = counts[group] + 1
            biggest[group] = max(biggest[group], size)
        else:
            counts[group] = 1
            biggest[group] = size
    if len(counts) == 0:
        return "I don't see anything on my list."
    groups = sorted(counts, key=biggest.get, reverse=True)   # biggest first
    phrases = []
    for name, place in groups[:MAX_SPOKEN]:
        count = counts[(name, place)]
        if count == 1:
            phrases.append(name + " " + place)
        else:
            phrases.append(str(count) + " " + plural(name) + " " + place)
    return ", ".join(phrases) + "."


# True if two pieces of text sit on the same line: their heights overlap by more
# than half the height of the shorter one. Each piece is [top, bottom, left, text].
def on_same_line(piece, other):
    overlap = min(piece[1], other[1]) - max(piece[0], other[0])
    shorter = min(piece[1] - piece[0], other[1] - other[0])
    return overlap > shorter / 2


# Turn a photo into the text the reader is sure about, in reading order:
# top line first, and left to right along each line.
def read_text(photo):
    result = reader(photo)
    if result.txts is None:                         # nothing that looks like text
        return "No text found."
    pieces = []                                     # each piece: [top, bottom, left, text]
    for corners, text, score in zip(result.boxes, result.txts, result.scores):
        if score >= MIN_TEXT_SCORE:
            top = min(point[1] for point in corners)        # corners are 4 (x, y) points
            bottom = max(point[1] for point in corners)
            left = min(point[0] for point in corners)
            pieces.append([top, bottom, left, text])
    if len(pieces) == 0:
        return "No text found."
    pieces.sort()                                   # highest on the page first
    lines = []                                      # each line: a list of pieces
    for piece in pieces:
        if len(lines) > 0 and on_same_line(lines[-1][0], piece):   # beside the last line's first piece
            lines[-1].append(piece)
        else:
            lines.append([piece])                   # start a new line
    sentences = []
    for line in lines:
        line.sort(key=lambda piece: piece[2])       # left to right, by each piece's left edge
        words = []
        for piece in line:
            words.append(piece[3])
        sentences.append(" ".join(words))
    return ". ".join(sentences) + "."


# Ask the distance sensor how far away the nearest thing in front is, in centimetres.
# Gives back None if the sensor doesn't answer, for example because a wire is loose.
def read_distance():
    try:
        bus.write_byte(SENSOR_ADDRESS, 81)          # 81 means "measure now"
        time.sleep(0.1)                             # measuring takes up to 70 ms
        answer = i2c_msg.read(SENSOR_ADDRESS, 2)    # ask for two bytes back
        bus.i2c_rdwr(answer)
    except OSError:
        return None
    high, low = list(answer)
    return high * 256 + low


# Turn the distance into a sentence such as "4 feet 11 inches."
# With USE_FEET = False it says metres instead, such as "1.5 metres."
def distance_sentence():
    centimetres = read_distance()
    if centimetres is None:
        return "The distance sensor is not answering."
    if not USE_FEET:
        if centimetres < 100:
            return str(centimetres) + " centimetres."
        return str(round(centimetres / 100, 1)) + " metres."
    total_inches = round(centimetres / 2.54)        # an inch is exactly 2.54 cm
    feet = total_inches // 12                       # // divides and drops what's left over
    inches = total_inches % 12                      # % gives what's left over
    if feet == 0:
        return amount(inches, "inch") + "."
    if inches == 0:
        return amount(feet, "foot") + "."
    return amount(feet, "foot") + " " + amount(inches, "inch") + "."


# Ask the PiSugar battery board how full the battery is, in percent.
# Its program, pisugar-server, answers on this Pi at port 8423 with a line such as
# "battery: 87.5". Gives back None if it doesn't answer, for example because it isn't installed.
def read_battery():
    try:
        connection = socket.create_connection(("127.0.0.1", 8423), timeout=2)
        connection.sendall(b"get battery\n")
        reply = connection.recv(1024).decode()      # such as "battery: 87.5"
        connection.close()
        return float(reply.split(":")[1])           # the number after the colon
    except (OSError, ValueError, IndexError):       # no answer, or not the answer we expected
        return None


# Move the volume one step "louder" or "quieter", and give back a sentence such as
# "Volume 3 of 5." It is spoken at the new volume, so you hear the change.
def change_volume(choice):
    global volume_step                              # change the volume_step made at start-up
    if choice == "louder" and volume_step < len(VOLUMES):
        volume_step = volume_step + 1
    if choice == "quieter" and volume_step > 1:
        volume_step = volume_step - 1
    make_sound("Looking.", "looking.wav")           # make the cue again, at the new volume
    return "Volume " + str(volume_step) + " of " + str(len(VOLUMES)) + "."


# Turn the battery level into a sentence such as "Battery 80 percent."
def battery_sentence():
    level = read_battery()
    if level is None:
        return "The battery level is not available."
    return "Battery " + str(round(level)) + " percent."


# Check the battery and say "Battery low" once when it drops below LOW_BATTERY.
# It warns again only after the battery has been charged well above that, so a
# reading that wobbles around the line doesn't warn again and again.
def check_battery():
    global battery_checked_at, battery_warned       # change the values made at start-up
    battery_checked_at = time.time()
    level = read_battery()
    if level is None:                               # no answer, so nothing to warn about
        return
    if level < LOW_BATTERY and not battery_warned:
        speak("Battery low, " + str(round(level)) + " percent.")
        battery_warned = True
    if level > LOW_BATTERY + 5:
        battery_warned = False


# Wait for a key press or a typed letter, and give back the choice:
# "identify", "read", "distance", "battery", "louder", "quieter", or "quit" (typed q only).
# Two keys pressed together: identify and distance mean "battery",
# read and distance mean "louder", and identify and read mean "quieter".
# A key still held from last time counts again, so holding a key repeats it.
# While it waits it checks the battery every BATTERY_CHECK_EVERY seconds, and after
# SLEEP_AFTER seconds with no choice the camera sleeps until a photo is needed.
def wait_for_choice():
    global camera_on, keyboard_on                   # change the values made at start-up
    if keyboard_on:
        print("Press a key, or type i (identify), r (read), d (distance), b (battery),")
        print("+ (louder), - (quieter) or q (quit), and press Enter.")
    started = time.time()
    while True:
        key = pressed_key()
        if key is not None:
            time.sleep(0.15)                        # give a second key time to go down too
            if identify_key.is_pressed and distance_key.is_pressed:
                return "battery"
            if read_key.is_pressed and distance_key.is_pressed:
                return "louder"
            if identify_key.is_pressed and read_key.is_pressed:
                return "quieter"
            return key                              # the key seen first, even if already let go
        if keyboard_on and select.select([sys.stdin], [], [], 0)[0]:   # a whole line was typed
            line = sys.stdin.readline()
            letter = line.strip().lower()
            if line == "":                          # the keyboard was closed, for example Control-D
                keyboard_on = False
            elif letter in LETTERS:
                return LETTERS[letter]
            else:
                print("Type i, r, d, b, +, - or q, then press Enter.")
        if time.time() - battery_checked_at > BATTERY_CHECK_EVERY:
            check_battery()
        if camera_on and time.time() - started > SLEEP_AFTER:
            camera.stop()                           # the camera is the biggest part we can switch off
            camera_on = False
        time.sleep(0.02)                            # check the keys 50 times a second


# Runs when IRIS is told to stop: at shutdown, or Control-C when run by hand.
def shut_down(signal_number, frame):
    speak("Shutting down.")
    sys.exit()


# ---------------- start up: the slow part, done once ----------------

print("Loading, please wait...")
camera = Picamera2()
config = camera.create_still_configuration(main={"size": PHOTO_SIZE, "format": "RGB888"})
camera.configure(config)
start_camera()                                      # first, so it settles while the rest loads
camera_on = True
keyboard_on = sys.stdin.isatty()                    # typed letters only work in a terminal
battery_checked_at = 0                              # 0 means "check as soon as IRIS is ready"
battery_warned = False                              # True once "Battery low" has been said
volume_step = START_STEP                            # changed by the volume keys
identify_key = Button(IDENTIFY_PIN)                 # each key joins its pin to ground when pressed
read_key = Button(READ_PIN)
distance_key = Button(DISTANCE_PIN)
bus = SMBus(1)                                      # I2C bus 1: physical pins 3 and 5
detector = YOLO(MODEL_FOLDER)
reader = RapidOCR()
voice = PiperVoice.load(VOICE_FILE)
make_sound("Looking.", "looking.wav")               # made once, played at every photo choice
photo = take_photo()                                # one practice run, so the first real
if photo is not None:                               # choice doesn't wait for anything to load
    identify(photo)
    read_text(photo)
signal.signal(signal.SIGTERM, shut_down)            # systemd's "please stop"
signal.signal(signal.SIGINT, shut_down)             # Control-C


# ---------------- the main loop ----------------

speak("Ready.")
while True:
    choice = wait_for_choice()
    if choice == "quit":
        break
    start = time.time()
    if choice == "distance":
        answer = distance_sentence()
    elif choice == "battery":
        answer = battery_sentence()
    elif choice == "louder" or choice == "quieter":
        answer = change_volume(choice)
    else:
        cue = play("looking.wav")                   # say "Looking" while the work happens
        photo = take_photo()
        if photo is None:                           # no photo came
            answer = "The camera is not answering. Check its cable."
        else:
            cv2.imwrite("last_photo.jpg", photo)    # save it, to look at later
            if choice == "identify":
                answer = identify(photo)
            else:
                answer = read_text(photo)
        cue.wait()                                  # let "Looking" finish before the answer
    print("That took", round(time.time() - start, 1), "seconds")
    speak(answer)

speak("Goodbye.")
