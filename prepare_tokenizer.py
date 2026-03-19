# import pickle
# from tensorflow.keras.preprocessing.text import Tokenizer

# captions_file = "captions.txt"

# captions = []

# with open(captions_file, 'r', encoding="utf-8") as f:
#     for line in f:

#         line = line.strip()

#         if len(line) == 0:
#             continue

#         parts = line.split('\t')

#         # Skip invalid lines
#         if len(parts) < 2:
#             continue

#         image_id = parts[0].split('.')[0]
#         caption = parts[1]

#         caption = "startseq " + caption + " endseq"

#         captions.append(caption)

# print("Total captions loaded:", len(captions))

# tokenizer = Tokenizer()
# tokenizer.fit_on_texts(captions)

# pickle.dump(tokenizer, open("models/tokenizer.pkl", "wb"))

# print("Tokenizer created successfully")



import pickle
from tensorflow.keras.preprocessing.text import Tokenizer

captions = []

with open("captions.txt", "r", encoding="utf-8") as f:

    next(f)  # skip header

    for line in f:

        parts = line.strip().split(",",1)

        if len(parts) < 2:
            continue

        caption = parts[1]

        caption = "startseq " + caption + " endseq"

        captions.append(caption)

print("Total captions:", len(captions))

tokenizer = Tokenizer()
tokenizer.fit_on_texts(captions)

print("Vocabulary size:", len(tokenizer.word_index)+1)

pickle.dump(tokenizer, open("models/tokenizer.pkl","wb"))

print("Tokenizer created successfully")