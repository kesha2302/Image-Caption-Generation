import string

def load_captions(filename):

    file = open(filename,'r')
    text = file.read()
    file.close()

    captions = {}

    for line in text.split('\n'):
        tokens = line.split(',')

        if len(tokens) < 2:
            continue

        image_id = tokens[0].split('.')[0]
        caption = " ".join(tokens[1:])

        if image_id not in captions:
            captions[image_id] = []

        captions[image_id].append(caption)

    return captions


def clean_captions(captions):

    table = str.maketrans('', '', string.punctuation)

    for key, caps in captions.items():

        for i in range(len(caps)):

            caption = caps[i]
            caption = caption.lower()
            caption = caption.translate(table)

            caption = caption.split()

            caption = [word for word in caption if len(word)>1]

            caption = "startseq " + " ".join(caption) + " endseq"

            caps[i] = caption