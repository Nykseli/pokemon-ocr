#!/usr/bin/env python3

import re
import sys

import cv2
import matplotlib.pyplot as plt
import numpy
import pytesseract
from pytesseract import Output


def read_text_tesseract(ocr_image):
    extracted_text = pytesseract.image_to_string(ocr_image, lang="eng")
    return extracted_text.strip()


def read_words_tesseract(ocr_image):
    data = pytesseract.image_to_data(ocr_image, lang="eng", output_type=Output.DICT)
    likely_words = []
    for idx, word in enumerate(data["text"]):
        word = word.strip()
        if not word:
            continue

        conf = data["conf"][idx]
        if conf < 0.5 or len(word) < 5:
            continue

        likely_words.append(word)
    return likely_words


def read_text_tesseract2(ocr_image, show):
    extracted_text = pytesseract.image_to_string(ocr_image, lang="eng")

    print("Extracted Text:")
    print(extracted_text.strip())

    data = pytesseract.image_to_data(ocr_image, lang="eng", output_type=Output.DICT)

    annotated_image = ocr_image.copy()

    for i, word in enumerate(data["text"]):
        word = word.strip()

        if not word:
            continue

        print("detected word:", word)

        try:
            confidence = float(data["conf"][i])
            print("confidence", confidence)
        except (ValueError, TypeError):
            continue

        if confidence < 0:
            continue

        x = int(data["left"][i])
        y = int(data["top"][i])
        w = int(data["width"][i])
        h = int(data["height"][i])

        cv2.rectangle(annotated_image, (x, y), (x + w, y + h), (255, 0, 0), 2)

    if show:
        plt.figure(figsize=(12, 7))
        plt.imshow(annotated_image)
        plt.title("Text Detection and Extraction")
        plt.axis("off")
        plt.tight_layout()
        plt.show()


class OCR:
    def __init__(self, img_path):
        self.img_path = img_path
        self.image = cv2.imread(self.img_path)
        self.num_re = re.compile("(\\d{1,3})\\s*\\/\\s*(\\d{0,3})", flags=re.MULTILINE)

    def prepare_number_img(self):
        height, width, _ = self.image.shape
        y1, y2 = int(height * 0.88), int(height * 0.98)
        x1, x2 = int(width * 0.05), int(width * 0.95)
        cropped = self.image[y1:y2, x1:x2]

        cropped_ = cropped.copy()

        # Grey + filters for better text contrast
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        thresh = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )

        return (cropped_, thresh)

    def match_number_text(self, text):
        match = self.num_re.search(text)
        if match:
            return (match.group(1), match.group(2))
        else:
            return None

    def get_card_numbers(self):
        (crop, thresh) = self.prepare_number_img()
        numbers = []
        text = read_text_tesseract(crop)
        numbers.append(self.match_number_text(text))

        thresh = read_text_tesseract(thresh)
        numbers.append(self.match_number_text(thresh))
        return numbers

    def prepare_name_img(self):
        height, width, _ = self.image.shape
        x1 = int(0)
        x2 = int(height * 0.18)
        y1 = int(0)
        y2 = int(width)
        cropped = self.image[x1:x2, y1:y2]
        cropped_ = cropped.copy()

        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = cv2.GaussianBlur(thresh, (5, 5), 0)

        return (cropped_, thresh)

    def get_card_name(self):
        # TODO: improve detection for names with multiple parts
        # TODO: filter out non ascii names
        (crop, thresh) = self.prepare_name_img()
        names = []
        text = read_words_tesseract(crop)
        names += text
        thresh = read_words_tesseract(thresh)
        names += thresh
        return names


if __name__ == "__main__":
    args = sys.argv
    if len(args) < 2:
        print("Give image as an argument")
        exit(0)


    # ocr = OCR("me5-5_en_024_std.jpg")
    ocr = OCR(args[1])
    print("likely nums", ocr.get_card_numbers())
    print("likely names", ocr.get_card_name())
