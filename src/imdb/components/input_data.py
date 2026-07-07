from src.imdb import logger
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras import layers
from tensorflow.keras.layers import Layer,Dense, Embedding
from src.imdb.config.configuration import input_dataConfig

class input_embed:
    def __init__(self,config:input_dataConfig):
        self.config=config
    def input_embed(self):
        d_model=self.config.d_model
        dataset=pd.read_csv('artifacts/data_ingestion/IMDB_Dataset.csv')
        sentences=dataset['review'].tolist()
        labels=dataset['sentiment']
        labels=labels.map({'positive':1,'negative':0})
        tokenizer= Tokenizer(num_words=self.config.num_words)
        tokenizer.fit_on_texts(sentences)

        sequences=tokenizer.texts_to_sequences(sentences)
        sequences=pad_sequences(sequences,maxlen=self.config.max_seq_len,padding='post')
        
        return sequences,labels,tokenizer
    

class positional_encoding:
    def __init__(self,config:input_dataConfig):
        self.config=config
    def positional_encoding(self):
      positions=np.arange(self.config.max_seq_len)[:,np.newaxis]
      dims=np.arange(self.config.d_model)[np.newaxis,:]
      angle_rates=1/np.power(10000,(2*(dims//2))/np.float32(self.config.d_model))
      angle_rads=positions*angle_rates
      pos_encoding=np.zeros((self.config.max_seq_len,self.config.d_model))
      pos_encoding[:,0::2]=np.sin(angle_rads[:,0::2])
      pos_encoding[:,1::2]=np.cos(angle_rads[:,1::2])
      return tf.cast(pos_encoding[np.newaxis,:,:],tf.float32)
    def get_embedding_layer(self):
        return layers.Embedding(self.config.num_words,self.config.d_model)
  