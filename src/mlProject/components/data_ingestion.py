import os
import urllib.request as request
import zipfile
from mlProject import logger
from mlProject.utils.common import get_size
from pathlib import Path
from mlProject.entity.config_entity import DataIngestionConfig


class DataIngestion:
    def __init__(self, config: DataIngestionConfig):
        self.config = config


    def download_file(self):
        if not os.path.exists(self.config.local_data_file):
            filename, headers = request.urlretrieve(
                url=self.config.source_URL,
                filename=self.config.local_data_file
            )
            logger.info(f"{filename} download! with following info: \n{headers}")
        else:
            logger.info(f"File already exists of size: {get_size(Path(self.config.local_data_file))}")


    def extract_zip_file(self):
        """Extracts the zip file into the data directory."""
        unzip_path = self.config.unzip_dir
        os.makedirs(unzip_path, exist_ok=True)
        with zipfile.ZipFile(self.config.local_data_file, 'r') as zip_ref:
            zip_ref.extractall(unzip_path)


    def ensure_data_ready(self):
        """Download and extract dataset if not already present."""
        csv_path = os.path.join(self.config.unzip_dir, "winequality-red.csv")
        if not os.path.exists(csv_path):
            logger.info("Dataset not found locally. Downloading...")
            self.download_file()
            self.extract_zip_file()
            logger.info(f"Dataset ready at: {csv_path}")
        else:
            logger.info(f"Dataset already present: {csv_path}")