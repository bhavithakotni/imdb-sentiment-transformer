from src.imdb.constant import *
from src.imdb.utilis.common import read_yaml,create_directions
from src.imdb.entity import DataingestionConfig,input_dataConfig,MHAConfig,ClassifierConfig
class ConfigurationManager:
    def __init__(self,config_filepath=config_file_path,params_filepath=params_file_path):
        self.config=read_yaml(config_filepath)
        self.params=read_yaml(params_filepath)
        create_directions([self.config.artifacts_root])
    def get_dataingestion_config(self)->DataingestionConfig:
        config=self.config.data_ingestion
        create_directions([config.root_dir])
        dataingestion_config=DataingestionConfig(root_dir=config.root_dir,local_file_dir=config.local_file_dir,
                                                 source_url=config.source_url,
                                                 unzip_dir=config.unzip_dir)
        return dataingestion_config
    def get_input_config(self)->input_dataConfig:
        config=self.config.input_data
        create_directions([config.root_dir])
        inputdataconfig=input_dataConfig(root_dir=config.root_dir,local_file=config.local_file,batch_size=self.params.batch_size,num_words=self.params.num_words,max_seq_len=self.params.max_seq_len,model_dir=config.model_dir,d_model=self.params.d_model,num_heads=self.params.num_heads,dff=self.params.dff)
        return inputdataconfig
    def get_mha_config(self)->MHAConfig:
        config=self.config.mha
        create_directions([config.root_dir])
        mhaconfig=MHAConfig(root_dir=config.root_dir,batch_size=self.params.batch_size,num_words=self.params.num_words,max_seq_len=self.params.max_seq_len,model_dir=config.model_dir,d_model=self.params.d_model,num_heads=self.params.num_heads,dff=self.params.dff)
        return mhaconfig
    def get_Classifierconfig(self)->ClassifierConfig:
        config=self.config.classifier
        create_directions([config.root_dir])
        classifier=ClassifierConfig(root_dir=config.root_dir,batch_size=self.params.batch_size,num_words=self.params.num_words,max_seq_len=self.params.max_seq_len,model_dir=config.model_dir,d_model=self.params.d_model,num_heads=self.params.num_heads,dff=self.params.dff)
        return classifier