import os

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import streamlit as st

from predict import (
    BEST_MODEL_PATH,
    MODEL_INFO_PATH,
    load_best_model,
    predict_digit,
    prepare_grayscale_image,
)


def create_probability_chart(probabilities, predicted_digit):
    """Create a simple Matplotlib bar chart showing probabilities for digits 0-9."""
    digits = list(range(10))
    percentages = probabilities * 100.0

    # Highlight the predicted digit bar so it stands out clearly.
    bar_colors = []
    for digit in digits:
        if digit == predicted_digit:
            bar_colors.append("#2563eb")
        else:
            bar_colors.append("#94a3b8")

    figure, axis = plt.subplots(figsize=(7, 3.5))
    axis.bar(digits, percentages, color=bar_colors)
    axis.set_xticks(digits)
    axis.set_ylim(0, 105)
    axis.set_xlabel("Digit Class (0-9)")
    axis.set_ylabel("Probability (%)")
    axis.set_title("Prediction Probabilities")

    for digit in digits:
        value = percentages[digit]
        axis.text(
            digit,
            value + 2,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    figure.tight_layout()
    return figure


def main():
    """Run the Streamlit Handwritten Digit Recognition web application."""
    st.set_page_config(
        page_title="Handwritten Digit Recognition",
        page_icon="🔢",
        layout="centered",
    )

    st.title("Handwritten Digit Recognition")
    st.write(
        "This web application uses a PyTorch Artificial Neural Network (ANN) "
        "trained on the MNIST dataset to recognize handwritten digits from 0 to 9. "
        "Experiments and model versions are tracked with MLflow."
    )

    # Check that the trained model exists before allowing predictions.
    if not os.path.exists(BEST_MODEL_PATH) or not os.path.exists(MODEL_INFO_PATH):
        st.error(
            "Best trained model not found. Please run `python train.py` first "
            "to train the neural network and save the best model."
        )
        st.stop()

    model, model_info = load_best_model()

    st.divider()

    # Digit Prediction section.
    st.subheader("Predict a Handwritten Digit")
    st.write(
        "Upload an image containing a single handwritten digit (0-9). "
        "The app automatically handles white backgrounds, transparent PNGs, "
        "off-center digits, faint/thin strokes, and light background noise."
    )

    uploaded_file = st.file_uploader(
        "Choose a digit image (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
    )

    invert_colors = st.checkbox(
        "Force invert image colors (only needed if auto-detection picks the wrong background)",
        value=False,
    )

    if uploaded_file is not None:
        try:
            uploaded_image = Image.open(uploaded_file)
            uploaded_image.load()
        except Exception:
            st.error("Could not read this image file. Please upload a valid PNG, JPG, or JPEG.")
            st.stop()

        processed_image = prepare_grayscale_image(
            uploaded_image,
            invert_colors=invert_colors,
        )

        # Display both the original uploaded image and the 28 x 28 model input.
        image_col_1, image_col_2 = st.columns(2)
        with image_col_1:
            st.image(uploaded_image, caption="Uploaded Image", width=220)
        with image_col_2:
            st.image(
                np.array(processed_image),
                caption="Processed 28 x 28 Grayscale Input",
                width=220,
            )

        predicted_digit, probabilities = predict_digit(
            uploaded_image,
            model,
            invert_colors=invert_colors,
        )
        confidence_percent = probabilities[predicted_digit] * 100.0

        st.success(
            f"Predicted Digit: **{predicted_digit}** "
            f"(Confidence: **{confidence_percent:.2f}%**)"
        )
        if confidence_percent < 60.0:
            st.warning(
                "Confidence is relatively low. Try a clearer, single-digit image, "
                "or toggle the invert colors option above if the preview looks wrong."
            )

        # Plot bar chart of all 10 class probabilities.
        chart_figure = create_probability_chart(probabilities, predicted_digit)
        st.pyplot(chart_figure)
        plt.close(chart_figure)

        # Also show exact probability values in plain text for easy reading.
        st.write("**Exact probabilities for all 10 digits:**")
        prob_col_1, prob_col_2 = st.columns(2)
        for digit in range(5):
            prob_col_1.write(f"Digit {digit}: {probabilities[digit] * 100:.2f}%")
        for digit in range(5, 10):
            prob_col_2.write(f"Digit {digit}: {probabilities[digit] * 100:.2f}%")

    with st.sidebar:
        st.header("About This Project")
        st.write(f"**Best Experiment:** {model_info['experiment_name']}")
        st.write(f"**MLflow Run ID:** `{model_info['run_id']}`")
        st.write(f"**Optimizer:** {model_info['optimizer']}")
        st.write(f"**Loss Function:** {model_info['loss_function']}")
        st.write(f"**Batch Size:** {model_info['batch_size']}")
        st.write(
            "To inspect all experiments in MLflow, run `mlflow ui --backend-store-uri "
            "sqlite:///mlflow.db` inside the project folder."
        )


if __name__ == "__main__":
    main()
