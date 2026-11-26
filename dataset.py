import os
from zipfile import ZipFile

# ==========================================
# STEP 1 : EXTRACT ZIP FILE
# ==========================================

zip_path = 'fer2013.zip'

with ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall('fer2013_extracted')

print("ZIP file extracted successfully!")

# ==========================================
# STEP 2 : CHECK DATASET FOLDERS
# ==========================================

print("\nFolders inside extracted dataset:\n")

print(os.listdir('fer2013_extracted'))

# ==========================================
# STEP 3 : TRAIN & TEST PATHS
# ==========================================

train_path = 'fer2013_extracted/train'
test_path = 'fer2013_extracted/test'

# ==========================================
# STEP 4 : VERIFY DATASET
# ==========================================

if os.path.exists(train_path):
    print("\nTrain folder found!")

    print("\nTrain emotions:")
    print(os.listdir(train_path))

else:
    print("\nTrain folder not found!")

if os.path.exists(test_path):
    print("\nTest folder found!")

    print("\nTest emotions:")
    print(os.listdir(test_path))

else:
    print("\nTest folder not found!")

print("\nDataset is ready for CNN training!")