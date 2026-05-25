import os

folders = ['images', 'models']

for folder in folders:
    os.makedirs(folder, exist_ok=True)

print('\nRunning EDA...')
os.system('python -m analysis.eda')

print('\nRunning Model Training...')
os.system('python -m analysis.model_training')

print('\nProject completed successfully.')