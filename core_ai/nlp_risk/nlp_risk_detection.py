import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

class NLPRiskDetection:
    def __init__(self, max_words=10000, max_sequence_length=100, embedding_dim=64):
        self.max_words = max_words
        self.max_sequence_length = max_sequence_length
        self.embedding_dim = embedding_dim
        self.tokenizer = Tokenizer(num_words=max_words, oov_token='<OOV>')
        self.model = self._build_model()
    
    def _build_model(self):
        model = Sequential([
            Embedding(input_dim=self.max_words, output_dim=self.embedding_dim, input_length=self.max_sequence_length),
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.2),
            Bidirectional(LSTM(64)),
            Dropout(0.2),
            Dense(64, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model
    
    def fit_tokenizer(self, texts):
        self.tokenizer.fit_on_texts(texts)
    
    def preprocess(self, texts):
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded_sequences = pad_sequences(sequences, maxlen=self.max_sequence_length, padding='post')
        return padded_sequences
    
    def train(self, texts, labels, epochs=10, batch_size=32, validation_split=0.2):
        self.fit_tokenizer(texts)
        X_train = self.preprocess(texts)
        y_train = np.array(labels)
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split
        )
        return history
    
    def predict(self, texts):
        X = self.preprocess(texts)
        predictions = self.model.predict(X)
        return predictions
    
    def save(self, model_path, tokenizer_path):
        self.model.save(model_path)
        import pickle
        with open(tokenizer_path, 'wb') as f:
            pickle.dump(self.tokenizer, f)
    
    def load(self, model_path, tokenizer_path):
        self.model = tf.keras.models.load_model(model_path)
        import pickle
        with open(tokenizer_path, 'rb') as f:
            self.tokenizer = pickle.load(f)

