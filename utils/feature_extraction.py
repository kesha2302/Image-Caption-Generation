import os
import numpy as np
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model
from tqdm import tqdm
import pickle

def extract_features(directory):

    model = VGG16()
    model = Model(inputs=model.inputs, outputs=model.layers[-2].output)

    features = {}

    for img_name in tqdm(os.listdir(directory)):

        path = directory + '/' + img_name

        image = load_img(path, target_size=(224,224))
        image = img_to_array(image)
        image = image.reshape((1,image.shape[0],image.shape[1],image.shape[2]))
        image = preprocess_input(image)

        feature = model.predict(image, verbose=0)

        img_id = img_name.split('.')[0]

        features[img_id] = feature

    return features


features = extract_features('dataset/Flickr8k_Dataset')

pickle.dump(features, open('models/features.pkl','wb'))