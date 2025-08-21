# main.py
from config import SparkJobConfig
from job import SparkPreprocessJob

def main():
    cfg = SparkJobConfig()
    job = SparkPreprocessJob(cfg)
    job.run()

if __name__ == "__main__":
    main()
