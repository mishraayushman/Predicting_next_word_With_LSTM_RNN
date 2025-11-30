import pandas as pd
import nltk
# import streamlit as st
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle   
import tensorflow as tf
from flask import Flask, request, render_template
application = Flask(__name__)
app = application

# loading the trained models 
model = load_model("F:\\Predicting_Next_Word\\next_word_model.h5")
with open("F:\\Predicting_Next_Word\\tokenizer.pkl", "rb") as handle:
    tkn = pickle.load(handle)

def predict_nxt_word(model, tokenizer, text, max_sequence_len):

    seq = tokenizer.texts_to_sequences([text])[0]
    # print("Sequence:", seq)
    if len(seq) >= max_sequence_len:
        seq = seq[-(max_sequence_len - 1):]

    seq = pad_sequences([seq], maxlen=max_sequence_len-1, padding='pre')
    seq = np.array(seq)
    predicted_probabilities = model.predict(seq)
    print("Predicted Probabilities:", predicted_probabilities)
    predicted_index = np.argmax(predicted_probabilities)
    # print(seq)
    # print(predicted_index)
    # print(seq)

    for word,index in tokenizer.word_index.items():
      # print(word,"->", index)
      if index == predicted_index:
        return word
    # return None

@app.route('/',methods=['get','post'])

def predict():
    if request.method == 'POST':
        text = request.form['text']
        max_sequence_len = model.input_shape[1] + 1  # This should match the max sequence length used during training
        predicted_word = predict_nxt_word(model, tkn, text, max_sequence_len)
        return render_template('index.html', predicted_word=predicted_word)
    return render_template('index.html')

if __name__ == "__main__":
    app.run(host="0.0.0.0",debug=True)