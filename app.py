import io

import pandas as pd
import requests
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas


API_URL = "https://testyray-image-classification-api.hf.space/predict/"
HEALTH_URL = "https://testyray-image-classification-api.hf.space/health"


st.set_page_config(
    page_title="Классификация изображений",
    page_icon="🖼️",
    layout="wide"
)


st.title("Классификация изображений")
st.write(
    "Приложение отправляет изображение на FastAPI backend, "
    "получает предсказанный класс и вероятности по всем классам."
)


def preprocess_image_client(image: Image.Image):
    """
    Предобработка изображения перед отправкой на API:
    - перевод в RGB
    - изменение размера до 224x224
    - сохранение в PNG-байты
    """
    image = image.convert("RGB")
    image = image.resize((224, 224), Image.LANCZOS)

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    image_bytes = buffer.getvalue()

    return image, image_bytes


def get_prediction(image_bytes: bytes):
    """
    Отправка изображения на FastAPI backend.
    """
    response = requests.post(
        API_URL,
        files={"file": ("image.png", image_bytes, "image/png")},
        timeout=60
    )

    response.raise_for_status()
    return response.json()


def show_prediction_result(result: dict):
    """
    Отображение результата классификации и вероятностей.
    """
    predicted_class_name = result["predicted_class_name"]
    confidence = result["confidence"]
    probabilities = result["probabilities"]

    st.success(
        f"Предсказанный класс: **{predicted_class_name}** "
        f"(уверенность: **{confidence:.2%}**)"
    )

    probabilities_df = pd.DataFrame({
        "Класс": list(probabilities.keys()),
        "Вероятность": list(probabilities.values())
    })

    probabilities_df["Вероятность, %"] = probabilities_df["Вероятность"] * 100

    st.subheader("Распределение вероятностей по классам")

    chart_df = probabilities_df.set_index("Класс")[["Вероятность"]]
    st.bar_chart(chart_df)

    st.dataframe(
        probabilities_df.style.format({
            "Вероятность": "{:.6f}",
            "Вероятность, %": "{:.2f}%"
        }),
        use_container_width=True
    )


with st.sidebar:
    st.header("Настройки")

    st.write("Backend API:")
    st.code(API_URL)

    if st.button("Проверить API"):
        try:
            health_response = requests.get(HEALTH_URL, timeout=30)
            health_response.raise_for_status()
            st.success("API работает")
            st.json(health_response.json())
        except Exception as e:
            st.error(f"API недоступен: {e}")


mode = st.radio(
    "Выберите способ ввода изображения:",
    ["Загрузить изображение", "Нарисовать изображение"]
)


if mode == "Загрузить изображение":
    uploaded_file = st.file_uploader(
        "Загрузите изображение",
        type=["jpg", "jpeg", "png", "bmp", "webp"]
    )

    if uploaded_file is not None:
        original_image = Image.open(uploaded_file)
        processed_image, image_bytes = preprocess_image_client(original_image)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Исходное изображение")
            st.image(original_image, use_container_width=True)

        with col2:
            st.subheader("Изображение после предобработки")
            st.image(processed_image, use_container_width=True)

        if st.button("Классифицировать изображение"):
            try:
                with st.spinner("Отправляем изображение на API..."):
                    result = get_prediction(image_bytes)

                show_prediction_result(result)

            except Exception as e:
                st.error(f"Ошибка при классификации: {e}")


elif mode == "Нарисовать изображение":
    st.write(
        "Нарисуйте изображение на холсте. "
        "После этого приложение отправит рисунок на API."
    )

    col_settings_1, col_settings_2, col_settings_3 = st.columns(3)

    with col_settings_1:
        stroke_width = st.slider("Толщина линии", 1, 50, 12)

    with col_settings_2:
        stroke_color = st.color_picker("Цвет линии", "#000000")

    with col_settings_3:
        background_color = st.color_picker("Цвет фона", "#FFFFFF")

    col1, col2 = st.columns(2)

    with col1:
        canvas_result = st_canvas(
            fill_color="rgba(0, 0, 0, 0)",
            stroke_width=stroke_width,
            stroke_color=stroke_color,
            background_color=background_color,
            height=400,
            width=400,
            drawing_mode="freedraw",
            key="canvas",
        )

    if canvas_result.image_data is not None:
        drawn_image = Image.fromarray(
            canvas_result.image_data.astype("uint8"),
            mode="RGBA"
        )

        processed_image, image_bytes = preprocess_image_client(drawn_image)

        with col2:
            st.subheader("Изображение после предобработки")
            st.image(processed_image, use_container_width=True)

        if st.button("Классифицировать рисунок"):
            try:
                with st.spinner("Отправляем рисунок на API..."):
                    result = get_prediction(image_bytes)

                show_prediction_result(result)

            except Exception as e:
                st.error(f"Ошибка при классификации: {e}")