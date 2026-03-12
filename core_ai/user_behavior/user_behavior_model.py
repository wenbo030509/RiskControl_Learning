import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding, Dropout
from tensorflow.keras.preprocessing.sequence import pad_sequences

class UserBehaviorSequenceModel:
    def __init__(self, max_sequence_length=100, embedding_dim=64, hidden_units=128):
        self.max_sequence_length = max_sequence_length
        self.embedding_dim = embedding_dim
        self.hidden_units = hidden_units
        self.model = self._build_model()
    
    def _build_model(self):
        model = Sequential([
            Embedding(input_dim=10000, output_dim=self.embedding_dim, input_length=self.max_sequence_length),
            LSTM(self.hidden_units, return_sequences=True),
            Dropout(0.2),
            LSTM(self.hidden_units),
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model
    
    def preprocess(self, sequences):
        padded_sequences = pad_sequences(sequences, maxlen=self.max_sequence_length, padding='post')
        return padded_sequences
    
    def train(self, X_train, y_train, epochs=10, batch_size=32, validation_split=0.2):
        X_train_padded = self.preprocess(X_train)
        y_train = np.array(y_train)
        history = self.model.fit(
            X_train_padded, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split
        )
        return history
    
    def predict(self, sequences):
        X_padded = self.preprocess(sequences)
        predictions = self.model.predict(X_padded)
        return predictions
    
    def save(self, path):
        self.model.save(path)
    
    def load(self, path):
        self.model = tf.keras.models.load_model(path)

