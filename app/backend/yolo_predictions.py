#!/usr/bin/env python
# coding: utf-8
import queue
from ultralytics import YOLO
import threading
import logging

from backend.model import PredictionRequest

format_str = "%(asctime)s: %(message)s"
logging.basicConfig(format=format_str, level=logging.INFO, datefmt="%H:%M:%S")


class YOLO_InferenceServer:

    def __init__(self, model):
        self.model = model
        self.yolo = YOLO(
            f"app/backend/.model/{model}.onnx",
            task="detect",
        )
        self.request_queue = queue.Queue(maxsize=1000)
        self.stopped = False

    def predict_objects(self, request: PredictionRequest):
        try:
            self.request_queue.put(request, block=False)
        except Exception as e:
            logging.error(f"Request queue is full. {e}")

    def start_inference_service(self):
        logging.info(f"Starting inference service {self.model}")
        thread = threading.Thread(target=self.inference, args=(), daemon=True)
        thread.start()

    def stop_inference_service(self):
        logging.info(f"Stopping inference service {self.model}")
        self.stopped = True

    def inference(self):
        logging.info(f"Inference thread {self.model}: starting")

        while True:
            request = self.request_queue.get(block=True)
            logging.info(f"Model {self.model}: processing {request.file_name}...")
            request.image_pred = self.yolo.predict(
                request.image_obj, conf=0.5, save=False
            )
            if self.stopped:
                break

        logging.info(f"Inference thread {self.model}: stopped")
