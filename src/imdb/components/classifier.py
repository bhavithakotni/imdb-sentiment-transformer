from src.imdb.components.input_data import input_embed,positional_encoding
from src.imdb.components.mha import TransformerEncoder
from src.imdb.entity import ClassifierConfig
from tensorflow.keras import layers
from tensorflow.keras.layers import Layer,Dense, Embedding
import tensorflow as tf
from src.imdb import logger
import pickle
class IMDBTransformer(tf.keras.Model):
    def __init__(self,config:ClassifierConfig,**kwargs):
        super().__init__(**kwargs)
        self.config=config
        self.embedding=layers.Embedding(config.num_words,config.d_model)
        self.encoder=TransformerEncoder(config)
        self.pool=layers.GlobalAveragePooling1D()
        self.dense1=layers.Dense(128,activation='relu')
        self.dropout=layers.Dropout(0.2)
        self.outer_layer=layers.Dense(1,activation='sigmoid')
    def call(self,x,training=False,pos_encoding=None):
        x=self.embedding(x)
        x*=tf.math.sqrt(tf.cast(self.config.d_model,tf.float32))
        if pos_encoding is not None:
            x+=pos_encoding
        x=self.encoder(x,training=training)
        x=self.pool(x)
        x=self.dense1(x)
        x=self.dropout(x,training=training)
        
        return self.outer_layer(x)
class Trainer:
    def __init__(self,config:ClassifierConfig):
        self.config=config
        self.model=IMDBTransformer(config)
        self.optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4)
        self.loss_fn=tf.keras.losses.BinaryCrossentropy()
        self.acc_metric=tf.keras.metrics.BinaryAccuracy()
    @tf.function
    def train_step(self,x,y,pos_encoding):
        with tf.GradientTape() as tape:
            predictions=self.model(x,training=True,pos_encoding=pos_encoding)
            loss=self.loss_fn(y,predictions)
        gradiants=tape.gradient(loss,self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradiants,self.model.trainable_variables))
        self.acc_metric.update_state(y,predictions)
        return loss
    def train(self,epochs:int=10):
        embed_obj=input_embed(self.config)
        sequences,labels=embed_obj.input_embed()
        pos_encoding=positional_encoding(self.config)
        pos_encoding=pos_encoding.positional_encoding()
        dataset=tf.data.Dataset.from_tensor_slices((sequences,labels))
        dataset=dataset.shuffle(10000).batch(self.config.batch_size)
        for epoch in range(epochs):
            self.acc_metric.reset_state()
            total_loss=0.0
            for step,(x,y)in enumerate(dataset):
                loss=self.train_step(x,y,pos_encoding)
                total_loss+=loss.numpy()
            avg_loss=total_loss/(step+1)
            acc=self.acc_metric.result().numpy()
            logger.info(f'Epoch{epoch+1}/{epochs}'
                        f'loss{avg_loss:.4f}'
                        f'accuracy:{acc:.4f}')
        self.model.save_weights(self.config.model_dir+'/weights/weights.h5')
        logger.info('MODEL WEIGHTS SAVED')
        with open ('artifacts/classifier/tokenizer.pkl','wb')as f:
            pickle.dump(embed_obj.tokenizer,f)
        logger.info('Tokenizersaved.')
