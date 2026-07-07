
import tensorflow as tf
from src.imdb.config.configuration import MHAConfig
from tensorflow.keras import layers
from tensorflow.keras.layers import Layer,Dense, Embedding
class Multiheadattention(tf.keras.layers.Layer):
  def __init__(self,config:MHAConfig,**kwargs):
    super().__init__(**kwargs)
    self.config=config
    assert self.config.d_model % self.config.num_heads==0
    self.depth=self.config.d_model//self.config.num_heads
    self.wq=layers.Dense(self.config.d_model)
    self.wk=layers.Dense(self.config.d_model)
    self.wv=layers.Dense(self.config.d_model)
    self.dense=layers.Dense(self.config.d_model)
  def split_heads(self,x,batch_size):
    x=tf.reshape(x,(batch_size,-1,self.config.num_heads,self.depth))
    return tf.transpose(x,perm=[0,2,1,3])
  def call(self,q,k,v,mask=None,training=False):
    batch_size=tf.shape(q)[0]
    q=self.split_heads(self.wq(q),batch_size)
    k=self.split_heads(self.wk(k),batch_size)
    v=self.split_heads(self.wv(v),batch_size)
    d_k=tf.cast(self.depth,tf.float32)
    score=tf.matmul(q,k,transpose_b=True)/tf.math.sqrt(d_k)
    if mask is not None:
      score+=(mask*-1e9)
    attention_weights=tf.nn.softmax(score,axis=-1)
    attention_output=tf.matmul(attention_weights,v)
    attention_output=tf.transpose(attention_output,perm=[0,2,1,3])
    concat_attention=tf.reshape(attention_output,(batch_size,-1,self.config.d_model))
    output=self.dense(concat_attention)
    return output,attention_weights
class TransformerEncoderBlock(tf.keras.layers.Layer):
  def __init__(self,config:MHAConfig,**kwargs):
    super().__init__(**kwargs)
    self.config=config
    self.mha=Multiheadattention(self.config)
    self.ffn=tf.keras.Sequential([layers.Dense(self.config.dff,activation='relu'),layers.Dense(self.config.d_model)])      
    self.layernorm1=layers.LayerNormalization(epsilon=1e-6)
    self.layernorm2=layers.LayerNormalization(epsilon=1e-6)
    self.dropout1=layers.Dropout(0.2)
    self.dropout2=layers.Dropout(0.2)
  def call(self,x,training=False,mask=None):
    output,attention_weights=self.mha.call(x,x,x,mask=None,training=training)
    output=self.dropout1(output,training=training)
    output1=self.layernorm1(output+x) 
    ffn_output=self.ffn(output1)
    ffn_output=self.dropout2(ffn_output,training=True)
    output2=self.layernorm2(output1+ffn_output)
    return output2
class TransformerEncoder(tf.keras.layers.Layer):
  def __init__(self,config:MHAConfig,**kwargs):
    super().__init__(**kwargs)
    self.config=config
    self.num_layers=self.config.num_heads
    self.enc_layers=[TransformerEncoderBlock(config)
    for i in range(self.num_layers)]
  def call(self,x,training=False,mask=None): 
    for layer in self.enc_layers:
      x = layer(x,training=training,mask=mask)
    return x  
            