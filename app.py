from flask import Flask, render_template, request
import numpy as np
import pickle
import os
from PIL import Image

from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import GlobalAveragePooling2D

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load caption model
model = load_model("models/caption_model.h5")

# Load tokenizer
tokenizer = pickle.load(open("models/tokenizer.pkl", "rb"))

# Reverse word index
index_word = {v: k for k, v in tokenizer.word_index.items()}

# max_length = 10
max_length = 34

# Load VGG16 feature extractor
base_model = VGG16(weights="imagenet", include_top=False)

vgg = Model(
    inputs=base_model.inputs,
    outputs=GlobalAveragePooling2D()(base_model.output)
)


# Extract image features
def extract_feature(image_path):

    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    image = img_to_array(image)
    image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))

    image = preprocess_input(image)

    feature = vgg.predict(image, verbose=0)

    return feature


# Convert id to word
def word_for_id(integer):
    return index_word.get(integer)


# Generate caption

def generate_caption(photo, beam_index=3):

    start = [tokenizer.word_index['startseq']]

    start_word = [[start, 0.0]]

    while len(start_word[0][0]) < max_length:

        temp = []

        for s in start_word:

            sequence = pad_sequences([s[0]], maxlen=max_length)

            preds = model.predict([photo, sequence], verbose=0)

            word_preds = np.argsort(preds[0])[-beam_index:]

            for w in word_preds:

                next_seq, prob = s[0][:], s[1]
                next_seq.append(w)
                prob += preds[0][w]

                temp.append([next_seq, prob])

        start_word = sorted(temp, reverse=False, key=lambda l: l[1])

        start_word = start_word[-beam_index:]

    start_word = start_word[-1][0]

    final_caption = []

    for i in start_word:

        word = word_for_id(i)

        if word is None:
            continue

        if word == "endseq":
            break

        if word != "startseq":
            final_caption.append(word)

    return " ".join(final_caption)

# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Predict caption
@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)

    file.save(filepath)

    photo = extract_feature(filepath)

    caption = generate_caption(photo)

    caption = caption.replace("startseq", "").replace("endseq", "").strip()

    return render_template(
        "index.html",
        caption=caption,
        image_path=filepath
    )


if __name__ == "__main__":
    app.run(debug=True)