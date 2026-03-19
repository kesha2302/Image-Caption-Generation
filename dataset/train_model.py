import numpy as np
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tensorflow.keras.models import Model

# -------------------------
# Load extracted features
# -------------------------

features = pickle.load(open("features.pkl", "rb"))

print("Total features:", len(features))


# -------------------------
# Load captions
# -------------------------

captions_dict = {}

with open("captions.txt", "r", encoding="utf-8") as f:

    next(f)  # skip header

    for line in f:

        parts = line.strip().split(",", 1)

        if len(parts) < 2:
            continue

        image_name = parts[0]
        caption = parts[1]

        image_id = image_name.replace(".jpg", "")

        caption = "startseq " + caption + " endseq"

        if image_id not in captions_dict:
            captions_dict[image_id] = []

        captions_dict[image_id].append(caption)

print("Total caption images:", len(captions_dict))


# -------------------------
# Prepare all captions
# -------------------------

all_captions = []

for key in captions_dict:
    for cap in captions_dict[key]:
        all_captions.append(cap)


# -------------------------
# Tokenizer
# -------------------------

tokenizer = Tokenizer()
tokenizer.fit_on_texts(all_captions)

vocab_size = len(tokenizer.word_index) + 1
max_length = 34

print("Vocabulary size:", vocab_size)


# -------------------------
# Create training data
# -------------------------

X1, X2, y = [], [], []

for image_id, captions in captions_dict.items():

    if image_id not in features:
        continue

    feature = features[image_id][0]

    for caption in captions:

        seq = tokenizer.texts_to_sequences([caption])[0]

        for i in range(1, len(seq)):

            in_seq = seq[:i]
            out_seq = seq[i]

            in_seq = pad_sequences([in_seq], maxlen=max_length)[0]

            X1.append(feature)
            X2.append(in_seq)
            y.append(out_seq)

X1 = np.array(X1)
X2 = np.array(X2)
y = np.array(y)

print("Training samples:", len(X1))


# -------------------------
# Define Model
# -------------------------

# Image feature input (512 from VGG16 GAP layer)

inputs1 = Input(shape=(512,))
fe1 = Dropout(0.5)(inputs1)
fe2 = Dense(256, activation="relu")(fe1)


# Text sequence input

inputs2 = Input(shape=(max_length,))
se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
se2 = Dropout(0.5)(se1)
se3 = LSTM(256)(se2)


# Decoder

decoder1 = add([fe2, se3])
decoder2 = Dense(256, activation="relu")(decoder1)

outputs = Dense(vocab_size, activation="softmax")(decoder2)


model = Model(inputs=[inputs1, inputs2], outputs=outputs)

model.compile(
    loss="sparse_categorical_crossentropy",
    optimizer="adam"
)

model.summary()


# -------------------------
# Train model
# -------------------------

model.fit(
    [X1, X2],
    y,
    epochs=20,
    batch_size=32
)


# -------------------------
# Save model
# -------------------------

model.save("caption_model.h5")

pickle.dump(tokenizer, open("tokenizer.pkl", "wb"))

print("Training completed and model saved.")