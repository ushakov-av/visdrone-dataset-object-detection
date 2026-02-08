from dataclasses import dataclass
from PIL.ImageFile import ImageFile
from ultralytics.engine.results import Results


@dataclass
class PredictionRequest:
    file_name: str
    image_obj: ImageFile
    image_pred: Results
