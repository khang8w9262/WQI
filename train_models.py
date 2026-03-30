from wqi_backend import WQIDataProcessor, WQIPredictionModel

def main():
    # Initialize data processor
    data_path = 'DATA New/water_index.csv'
    processor = WQIDataProcessor(data_path)
    
    # Load and preprocess data
    processor.load_data()
    processor.preprocess_data()
    
    # Initialize and train models
    model = WQIPredictionModel(processor)
    results = model.train_models()
    
    print("\nHuấn luyện hoàn tất!")

if __name__ == "__main__":
    main() 