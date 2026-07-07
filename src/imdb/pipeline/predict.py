from src.imdb.config.configuration import ConfigurationManager
from src.imdb.components.classifier import ClassifierConfig,Trainer,IMDBTransformer
import pickle
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from src import logger
stage_name="classifier"
class classifierPipeline:
    def __init__(self):
        pass
    def main(self):
        
        config=ConfigurationManager()
        classifier=config.get_Classifierconfig()
        predictor=PredicitionPipeline(config)
        result=predictor.predict('this movie was great!')
        train=Trainer(config=classifier)
        train.train(epochs=10)
        
class PredicitionPipeline:
    def __init__(self,config:ClassifierConfig):
        self.config=config
        self.model=IMDBTransformer(config)
        self.model.load_weights('artifacts/classifier/model_dir/weights/weights.h5')
        with open('artifacts/classifier/tokenizer.pkl','rb')as f:
            self.tokenizer=pickle.load(f)
    def predict(self,review:str):
        seq=self.tokenizer.texts_to_sequences([review])
        seq=pad_sequences(seq,maxlen=self.config.max_seq_len,padding='post')
        seq=tf.cast(seq,tf.int32)
        prediction=self.model(seq,training=False)
        score=float(prediction.numpy()[0][0])
        return {"sentiment" : "Positive 😊" if score >= 0.5 else "Negative 😞",}

         
if __name__ == "__main__":
    try:
        logger.info(f">>>>>>stage{stage_name}started<<<<<<")
        obj=classifierPipeline()
        obj.main()
        logger.info(f">>>>>>stage{stage_name} completed<<<<<<\n\nx===============x")
    except Exception as e:
        logger.exception(e)
        raise e