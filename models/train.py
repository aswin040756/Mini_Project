"""Optional standalone script to (re)train and save the student score model."""
from services.ml import train_and_save_model


if __name__ == "__main__":
    pipeline = train_and_save_model()
    print("Trained and saved student score model:", pipeline)
