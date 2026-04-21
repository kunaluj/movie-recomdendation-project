import pickle

model = pickle.load(open("outputs/model.pkl","rb"))
scaler = pickle.load(open("outputs/scaler.pkl","rb"))