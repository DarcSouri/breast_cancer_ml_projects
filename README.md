# breast_cancer_ml_projects

Project 1:
Description - Using the Wisconsin breast cancer dataset, I built a simple ML model that learned how to classify a breast cancer tumor as malignant or benign

About the dataset:
The Wisconsin breast cancer dataset has a total of 30 features including elements like mass_size, mass_density etc.
I loaded the breast cancer dataset using 'load_breast_cancer' from scikit-learn (569 samples, 30 features; 212 malignant, 357 benign)

Method:
80/20 stratified train/test split (random_state=42)
StandardScaler, fitted on the training set only
Two models: logistic regression (a single nn.Linear) and an MLP (30 → 16 → 1, ReLU)
BCEWithLogitsLoss, SGD with learning rate 0.1, full-batch training



