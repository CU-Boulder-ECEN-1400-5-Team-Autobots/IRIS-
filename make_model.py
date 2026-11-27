# make_model.py: builds the detector that iris.py uses. Run it once, and again
# every time you change WORDS:   python make_model.py
#
# It takes YOLOE, turns your words into numbers, and saves a copy with those numbers
# already inside, in the NCNN format that runs fastest on a Raspberry Pi. iris.py
# then never needs the 254 MB text encoder, so it starts several seconds faster.

from ultralytics import YOLOE

WORDS = ["person", "door", "stairs", "chair", "table", "car", "bus", "bicycle",
         "stop sign", "sign", "bottle", "cup", "phone", "book", "laptop", "dog"]

detector = YOLOE("yoloe-26s-seg.pt")      # downloads the detector the first time
detector.set_classes(WORDS)               # downloads the text encoder the first time
detector.export(format="ncnn")            # writes the folder yoloe-26s-seg_ncnn_model
