import pickle

features = pickle.load(open("models/features.pkl", "rb"))

print("Total features:", len(features))

print("\nFirst 10 image IDs:")

for k in list(features.keys())[:10]:
    print(k)