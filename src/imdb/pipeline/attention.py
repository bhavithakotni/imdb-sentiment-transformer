from src.imdb.config.configuration import ConfigurationManager
from src.imdb.components.mha import Multiheadattention,TransformerEncoder
from src.imdb.pipeline.input import InputPipeline
from src import logger

stage_name='multiheadattention'
class MHAPipeline:
  def __init__(self):
    obj=InputPipeline()
    self.x=obj.main()

    pass
  def main(self):
    x=self.x
    config=ConfigurationManager()
    mha_config=config.get_mha_config()
    mha=Multiheadattention(config=mha_config)
    mha.multiheads()
    encode=TransformerEncoder(mha_config)
    encode=encode.call(x)
    return encode
if __name__ == "__main__":
    try:
        logger.info(f">>>>>>stage{stage_name}started<<<<<<")
        obj = MHAPipeline()
        obj.main()
        logger.info(f">>>>>>stage{stage_name} completed<<<<<<\n\nx===============x")
    except Exception as e:
        logger.exception(e)
        raise e 
