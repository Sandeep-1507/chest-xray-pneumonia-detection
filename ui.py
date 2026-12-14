
import streamlit as st

st.set_page_config(
    page_title="Multimodal Fusion Network",
    page_icon="🩺",
    layout="centered"
)

st.title("Multimodal Fusion Network for Pneumonia Detection")

st.write(
    "Upload a chest X-ray image and enter the patient's "
    "clinical information from the NIH dataset."
)

st.divider()

# Step 1: Upload Chest X-ray

st.header("1. Upload Chest X-ray Image")

image = st.file_uploader(
    "Choose Chest X-ray Image",
    type=["png", "jpg", "jpeg"]
)

if image:
    st.image(
        image,
        caption="Uploaded Chest X-ray",
        use_container_width=True
    )

st.divider()

# Step 2: Enter NIH Clinical Information

st.header("2. Enter Patient Information")

age = st.number_input(
    "Patient Age",
    min_value=1,
    max_value=100,
    value=25
)

sex = st.selectbox(
    "Sex",
    ["Male", "Female"]
)

view_position = st.selectbox(
    "View Position",
    ["AP", "PA"]
)

st.divider()

# Step 3: Submit Details

if st.button("Submit Patient Details", use_container_width=True):

    if image is None:
        st.error("Please upload a Chest X-ray image.")

    else:
        st.success("Patient information submitted successfully!")

        st.subheader("Submitted Information")

        st.write("Chest X-ray:", image.name)
        st.write("Age:", age)
        st.write("Sex:", sex)
        st.write("View Position:", view_position)

        st.info(
            "The EfficientNet-B0 image branch and clinical "
            "feature branch will be integrated here for "
            "multimodal pneumonia prediction."
        )
