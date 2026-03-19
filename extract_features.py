import os
import pickle
from tqdm import tqdm

from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D

IMAGE_DIR = "dataset/images"

base_model = VGG16(weights="imagenet", include_top=False)

model = Model(
    inputs=base_model.inputs,
    outputs=GlobalAveragePooling2D()(base_model.output)
)

features = {}

for img_name in tqdm(os.listdir(IMAGE_DIR)):

    path = os.path.join(IMAGE_DIR, img_name)

    image = load_img(path, target_size=(224,224))
    image = img_to_array(image)

    image = image.reshape((1,image.shape[0],image.shape[1],image.shape[2]))
    image = preprocess_input(image)

    feature = model.predict(image, verbose=0)

    img_id = img_name.split('.')[0]

    features[img_id] = feature

pickle.dump(features, open("models/features.pkl","wb"))

print("Feature extraction completed")