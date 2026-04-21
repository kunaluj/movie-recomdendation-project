def predict_movie(data, model, scaler):
    data_scaled = scaler.transform([data])
    return model.predict(data_scaled)