from src.imdb.pipeline.data_ingestion import DataingestionPipeline
from src.imdb.pipeline.input import InputPipeline
from src.imdb.pipeline.attention import MHAPipeline
from src.imdb.pipeline.predict import classifierPipeline,PredicitionPipeline
from src.imdb import logger



stage_name= "dataingestion "

try:
    logger.info(f">>>>>>stage{stage_name}started<<<<<<")
    obj = DataingestionPipeline()
    obj.main()
    logger.info(f">>>>>>stage{stage_name} completed<<<")
except Exception as e:
    logger.exception(e)
    raise e  
      
stage_name="inputdata "

try:
    logger.info(f">>>>>>stage{stage_name}started<<<<<<")
    obj = InputPipeline()
    obj.main()        
    logger.info(f">>>>>>stage{stage_name} completed<<<<<<\n\nx===============x")
except Exception as e:
    logger.exception(e)
    raise e  
stage_name='multiheadattention'
try:
    logger.info(f">>>>>>stage{stage_name}started<<<<<<")
    obj = MHAPipeline()
    obj.main()        
    logger.info(f">>>>>>stage{stage_name} completed<<<<<<\n\nx===============x")
except Exception as e:
    logger.exception(e)
    raise e  
try:
    logger.info(f">>>>>>stage{stage_name}started<<<<<<")
    obj=classifierPipeline()
    obj.main()
    obj = PredicitionPipeline()
    obj.main()
    logger.info(f">>>>>>stage{stage_name} completed<<<<<<\n\nx===============x")
except Exception as e:
    logger.exception(e)
    raise e