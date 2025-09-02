
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM, GRU, Bidirectional, Conv1D, MaxPooling1D, Flatten, RepeatVector
from tensorflow.keras.optimizers import Adam

def build_lstm(input_shape, num_classes):
    m = Sequential([
        LSTM(32, return_sequences=True, input_shape=input_shape),
        Dropout(0.3),
        LSTM(32),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ])
    m.compile(loss="categorical_crossentropy", optimizer=Adam(), metrics=["accuracy"])
    return m

def build_bigru(input_shape, num_classes):
    m = Sequential([
        Bidirectional(GRU(32, return_sequences=True), input_shape=input_shape),
        Dropout(0.3),
        Bidirectional(GRU(32)),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ])
    m.compile(loss="categorical_crossentropy", optimizer=Adam(), metrics=["accuracy"])
    return m

def build_cnn_bigru(input_shape, num_classes):
    m = Sequential([
        Conv1D(32,15,activation="relu",input_shape=input_shape),
        Conv1D(16,12,activation="relu"),
        MaxPooling1D(2),
        Dropout(0.3),
        Flatten(),
        RepeatVector(2),
        Bidirectional(GRU(24,activation="relu")),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ])
    m.compile(loss="categorical_crossentropy", optimizer=Adam(), metrics=["accuracy"])
    return m
