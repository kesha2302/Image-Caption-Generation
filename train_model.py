import numpy as np
import pickle
import random

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam


# -----------------------------
# Load features
# -----------------------------

features = pickle.load(open("models/features.pkl","rb"))
print("Total image features:",len(features))


# -----------------------------
# Load tokenizer
# -----------------------------

tokenizer = pickle.load(open("models/tokenizer.pkl","rb"))

vocab_size = len(tokenizer.word_index) + 1
print("Vocabulary size:",vocab_size)

max_length = 34


# -----------------------------
# Load captions
# -----------------------------

captions_dict = {}

with open("captions.txt","r",encoding="utf-8") as f:

    next(f)

    for line in f:

        parts = line.strip().split(",",1)

        if len(parts) < 2:
            continue

        img_name = parts[0]
        caption = parts[1]

        img_id = img_name.split(".")[0]

        caption = "startseq " + caption + " endseq"

        if img_id not in captions_dict:
            captions_dict[img_id] = []

        captions_dict[img_id].append(caption)

print("Images with captions:",len(captions_dict))


# -----------------------------
# Data Generator (LOW RAM)
# -----------------------------

def data_generator(batch_size=32):

    X1, X2, y = [], [], []

    while True:

        for img_id, captions in captions_dict.items():

            if img_id not in features:
                continue

            photo = features[img_id][0]

            for caption in captions:

                seq = tokenizer.texts_to_sequences([caption])[0]

                for i in range(1,len(seq)):

                    in_seq = seq[:i]
                    out_seq = seq[i]

                    in_seq = pad_sequences([in_seq],maxlen=max_length)[0]

                    out_seq = to_categorical([out_seq],num_classes=vocab_size)[0]

                    X1.append(photo)
                    X2.append(in_seq)
                    y.append(out_seq)

                    if len(X1) == batch_size:

                        yield [np.array(X1),np.array(X2)], np.array(y)

                        X1, X2, y = [], [], []


# -----------------------------
# Model Architecture
# -----------------------------

def define_model():

    # Image feature branch
    inputs1 = Input(shape=(512,))
    fe1 = Dropout(0.4)(inputs1)
    fe2 = Dense(256,activation="relu")(fe1)

    # Text branch
    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size,256,mask_zero=True)(inputs2)
    se2 = Dropout(0.4)(se1)
    se3 = LSTM(256)(se2)

    # Decoder
    decoder1 = add([fe2,se3])
    decoder2 = Dense(256,activation="relu")(decoder1)

    outputs = Dense(vocab_size,activation="softmax")(decoder2)
    

    model = Model(inputs=[inputs1,inputs2],outputs=outputs)

    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=0.0003),
        metrics=["accuracy"]
    )

    return model


model = define_model()

model.summary()


# -----------------------------
# Training
# -----------------------------

batch_size = 32

steps = 1500

model.fit(
    data_generator(batch_size),
    steps_per_epoch=steps,
    epochs=25,
    verbose=1
)


# -----------------------------
# Save model
# -----------------------------

model.save("models/caption_model.h5")

print("Training completed successfully")