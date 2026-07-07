from src.imdb.config.configuration import ConfigurationManager
from src.imdb.components.input_data import input_embed,positional_encoding
from src import logger
stage_name="inputdata"
class InputPipeline:
    def __init__(self):
        pass
    def main(self):
        config=ConfigurationManager()
        inputconfig=config.get_input_config()
        inputdata=input_embed(config=inputconfig)
        input_embeding=inputdata.input_embed()
        positional_encoding1=positional_encoding(config=inputconfig)
        positional_encoding1=positional_encoding1.positional_encoding()
        x=input_embeding+positional_encoding1
        return x
if __name__ == "__main__":
    try:
        logger.info(f">>>>>>stage{stage_name}started<<<<<<")
        obj = InputPipeline()
        obj.main()
        logger.info(f">>>>>>stage{stage_name} completed<<<<<<\n\nx===============x")
    except Exception as e:
        logger.exception(e)
        raise e