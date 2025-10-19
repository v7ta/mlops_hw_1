import argparse
import os
import sys
import pandas as pd
import time
import logging
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from datetime import datetime
import json
import matplotlib.pyplot as plt
import seaborn as sns
sys.path.append(os.path.abspath('./src'))
from preprocessing import load_train_data, run_preproc
from scorer import make_pred, get_feature_importances, model_th

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/app/logs/service.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ProcessingService:
    def __init__(self, feature_importances=False, density_plot=False):
        logger.info('Initializing ProcessingService...')
        self.input_dir = '/app/input'
        self.output_dir = '/app/output'
        self.train = load_train_data()
        self.feature_importances = feature_importances
        self.density_plot = density_plot
        logger.info('Service initialized')

    def process_single_file(self, file_path):
        try:
            logger.info('Processing file: %s', file_path)
            input_df = pd.read_csv(file_path).drop(columns=['name_1', 'name_2', 'street', 'post_code'])

            logger.info('Starting preprocessing')
            processed_df = run_preproc(self.train, input_df)
            
            logger.info('Making prediction')
            pred = make_pred(processed_df, file_path)
            submission = pred.copy()
            submission['prediction'] = (submission['prediction'] > model_th) * 1

            logger.info('Prepraring submission file')
            # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # output_filename = f"predictions_{timestamp}_{os.path.basename(file_path)}"
            output_filename = f"predictions_{os.path.basename(file_path)}"
            submission.to_csv(os.path.join(self.output_dir, output_filename), index=False)
            logger.info('Predictions saved to: %s', output_filename)

            if self.feature_importances:
                self.save_feature_importances(processed_df)
            if self.density_plot:
                self.save_density_plot(pred)

        except Exception as e:
            logger.error('Error processing file %s: %s', file_path, e, exc_info=True)
            return
    
    def save_feature_importances(self, processed_df):
        logger.info('Saving feature importances...')
        feature_importances = get_feature_importances()
        feature_importances_df = pd.DataFrame({
            'feature': processed_df.columns,
            'importance': feature_importances
        })
        top5 = feature_importances_df.sort_values('importance', ascending=False).head(5)
        top5_dict = dict(zip(top5['feature'], top5['importance']))
        with open(os.path.join(self.output_dir, 'top5_feature_importances.json'), 'w') as f:
            json.dump(top5_dict, f, indent=2)
        logger.info('Feature importances saved to: %s', 'top5_feature_importances.json')
    
    def save_density_plot(self, data_df):
        logger.info('Saving density plot...')
        pred = data_df['prediction']
        sns.histplot(pred, bins=10, kde=True)
        plt.savefig(os.path.join(self.output_dir, 'density_plot.png'))
        plt.close()
        logger.info('Density plot saved to: %s', 'density_plot.png')

class FileHandler(FileSystemEventHandler):
    def __init__(self, service):
        self.service = service

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(".csv"):
            logger.debug('New file detected: %s', event.src_path)
            self.service.process_single_file(event.src_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='ML Fraud Detection Service')
    parser.add_argument('--feature_importance', action='store_true', help='Save feature importance')
    parser.add_argument('--density_plot', action='store_true', help='Save density plot')
    args = parser.parse_args()
    logger.info('Starting ML scoring service...')
    service = ProcessingService(args.feature_importance, args.density_plot)
    observer = Observer()
    observer.schedule(FileHandler(service), path=service.input_dir, recursive=False)
    observer.start()
    logger.info('File observer started')
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info('Service stopped by user')
        observer.stop()
    observer.join()