#imports
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import sqlite3
import pandas as pd
import torch
import torch.nn as nn


#load data
data = load_breast_cancer()
X = data.data #features
Y = data.target #targets

#make dataframe, add target column
df = pd.DataFrame(X, columns=data.feature_names)
df["target"] = Y
df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
df.columns = [c.replace(" ", "_") for c in df.columns]

#connect to sqlite database
conn = sqlite3.connect("breast_cancer.db")
df.to_sql("samples", conn, if_exists="replace", index=True, index_label="id")
df = pd.read_sql_query("SELECT * FROM samples", conn)
conn.close()

#test prints
#print(df.shape)
#print(df.head())
#print(df["diagnosis"].value_counts())

#define model features and target
X = df.drop(columns=["id", "target", "diagnosis"])
y = df["target"].values

#split to test and train data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y) # random_state helps with reproducibility, stradify makes classes balanced

#print(X_train.shape, X_test.shape)
#print(y_train.mean(), y_test.mean())

#standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


#print(X_train.mean(axis=0)[:5])
#print(X_train.std(axis=0)[:5])
#print(X_test.mean(axis=0)[:5])

#convert arrays to torch tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1) #-1 indicates to infer dimention from the initial array
y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

#print(X_train.shape, y_train.shape)
#print(X_train.dtype, y_train.dtype)
#print(y_test[:5])

#define logistic regression model
class LogisticRegressionModule(nn.Module):
    #initialise 
    def __init__(self, n_features):
        super().__init__()
        self.linear = nn.Linear(n_features, 1)
    #forward pass (x @ W.T + b)
    def forward(self, x):
        return self.linear(x)
    

class MLPModule(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
    def forward(self, x):
        return self.net(x)

#define model, loss function, optimizer
model = MLPModule(30)
#print(model)
out = model(X_train[:5])
#print(out.shape)
#print(out)
#print(sum(p.numel() for p in model.parameters())) # number of trainable parameters 

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

#train model

'''#single training step

logits = model(X_train)
loss = criterion(logits, y_train)
print("Initial loss:", loss.item())

loss.backward()
print(model.linear.weight.grad.shape)
print(model.linear.weight.grad[0][:5])

optimizer.step()
optimizer.zero_grad()

logits = model(X_train)
loss = criterion(logits, y_train)
print("Final loss:", loss.item())'''

#training loop 

n_epochs = 500

for epoch in range(n_epochs):
    logits = model(X_train)
    loss = criterion(logits, y_train)

    if epoch == 0:
        print("Initial loss:", loss.item())

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: loss = {loss.item()}")

print("Final loss:", loss.item())


#evaluate model
model.eval() # set to eval model
with torch.no_grad(): # turns gradient tracking off
    train_pred = (torch.sigmoid(model(X_train)) > 0.5).float() # gives a 1 or 0 based on the probability
    test_prob = torch.sigmoid(model(X_test))
    test_pred = (test_prob > 0.5).float()

train_acc = (train_pred == y_train).float().mean().item() # accuracy of the training set predictions by getting 1 or 0, then taking the mean (gives accuracy). item() converts to a python float
test_acc = (test_pred == y_test).float().mean().item()
print(f"train accuracy: {train_acc:.3f}")
print(f"test accuracy:  {test_acc:.3f}")

print("Confusion matrix for test set:")
print(confusion_matrix(y_test, test_pred))

#[[ true malignant, predicted malignant     true malignant, predicted benign ],
 #[ true benign,    predicted malignant     true benign,    predicted benign ]]  # format for confusion matrix

#test for which model is being used
#print(model)
#print(sum(p.numel() for p in model.parameters()))