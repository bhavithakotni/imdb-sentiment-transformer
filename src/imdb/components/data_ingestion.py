import urllib.request as request
import zipfile
import os
from pathlib import Path
from src.imdb import logger
import shutil
from src.imdb.config.configuration import DataingestionConfig

from src.imdb.utilis.common import get_size
class Dataingestion:
    def __init__(self,config:DataingestionConfig):
        self.config=config
        shutil.copy(self.config.source_url,self.config.local_file_dir)

    def extract_zip_file(self):
        unzip_path=self.config.unzip_dir
        os.makedirs(unzip_path,exist_ok=True)
        with zipfile.ZipFile(self.config.local_file_dir,'r')as zip_ref:
            zip_ref.extractall(unzip_path)
        logger.info(f"extracted to :{unzip_path}")
