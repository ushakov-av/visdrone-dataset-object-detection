import streamlit as st
from PIL import Image
import time

from backend.model import PredictionRequest
from backend.yolo_predictions import YOLO_InferenceServer

st.set_page_config(
    page_title="Детекция объектов", layout="wide", page_icon="./images/object.png"
)

st.header("Детекция объектов на картинке")
st.write("Загрузите картинку для детекции")

with st.spinner("Подождите пока модель загружается"):
    if "yolo11n" not in st.session_state:
        yolo11n = YOLO_InferenceServer("yolo11n")
        yolo11n.start_inference_service()
        st.session_state["yolo11n"] = yolo11n
    if "yolo11m" not in st.session_state:
        yolo11m = YOLO_InferenceServer("yolo11m")
        yolo11m.start_inference_service()
        st.session_state["yolo11m"] = yolo11m


def upload_image():
    # Upload Image
    image_file = st.file_uploader(label="Загрузите картинку")
    if image_file is not None:
        size_mb = image_file.size / (1024**2)
        file_details = {
            "имя_файла": image_file.name,
            "тип_файла": image_file.type,
            "размер_файла": "{:,.2f} MB".format(size_mb),
        }
        # st.json(file_details)
        # validate file
        if file_details["тип_файла"] in ("image/png", "image/jpeg"):
            st.success("Валидный тип файла картинки (png или jpeg)")
            return {"file": image_file, "details": file_details}

        else:
            st.error("Невалидный тип файла")
            st.error("Загружайте только png,jpg, jpeg")
            return None


def main():
    object = upload_image()

    if object:
        image_obj = Image.open(object["file"])

        col1, col2 = st.columns(2)

        with col1:
            st.info("Загруженная Картинка")
            st.image(image_obj)

        image_pred = None

        with col2:
            st.subheader("Информация о загруженном файле")
            st.json(object["details"])

            buttonYolo11n = st.button("Детекция с YOLO11n")
            if buttonYolo11n:
                with st.spinner("Ожидайте... Выполняется детекция"):
                    st.session_state["chosen_model"] = "YOLO11n"
                    image_pred = detect_objects(
                        object, image_obj, st.session_state["yolo11n"], 0.05
                    )

            buttonYolo11m = st.button("Детекция с YOLO11m")
            if buttonYolo11m:
                with st.spinner("Ожидайте... Выполняется детекция"):
                    st.session_state["chosen_model"] = "YOLO11m"
                    image_pred = detect_objects(
                        object, image_obj, st.session_state["yolo11m"], 0.2
                    )

        if image_pred:
            st.subheader("Предсказанные объекты")
            st.caption(
                f"Предсказанные объекты с помощью {st.session_state['chosen_model']} модели"
            )
            st.image(image_pred[0].plot())
            del st.session_state["chosen_model"]


def detect_objects(object, image_obj, inference_server, sleep_time):
    print(f"Submitted image for inference: {object['file']}")
    request = PredictionRequest(object["file"], image_obj, None)
    inference_server.predict_objects(request)
    while not request.image_pred:
        time.sleep(sleep_time)
    return request.image_pred


if __name__ == "__main__":
    main()
