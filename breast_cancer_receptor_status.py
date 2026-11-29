import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix
import torch
import torch.nn as nn
from itertools import combinations




# download data for breast cancer receptor status prediction and check column content
expr = pd.read_csv("brca_tcga_pan_can_atlas_2018/data_mrna_seq_v2_rsem.txt", sep="\t") # 'sep="\t"' specifies that the data is tab-separated
#print(expr.shape)
#print(expr.iloc[:5, :5])

clin = pd.read_csv("brca_tcga/data_clinical_patient.txt", sep="\t", comment="#") # c'comment='#' ignores the first few lines of the file (not part of data)
#print(clin.shape)
#print(clin.columns.tolist())

#inspect labels and IDs

#print(clin["ER_STATUS_BY_IHC"].value_counts(dropna=False))
#print(clin["PATIENT_ID"].head())
#rint(expr.columns[2:5].tolist()) #check first few sample tumor IDs 

# create the label and write as 0/1 for ER status
clin = clin[clin["ER_STATUS_BY_IHC"].isin(["Positive", "Negative"])].copy() # filter out rows with missing or unknown ER status
clin["er"] = (clin["ER_STATUS_BY_IHC"] == "Positive").astype(int) # convert to 0/1
#print(clin.shape)
#print(clin["er"].value_counts())

sample_ids = expr.columns[2:] # get the complete ids of the tumor samples
patient_ids = [s[:12] for s in sample_ids] # get the first 12 characters of the sample ids to remove duplicates with 01 or 02 suffixes
#print(len(sample_ids), len(set(patient_ids))) # check for duplicates - set() creates a set that doesnt have dublicates
#print(pd.Series([s[13:] for s in sample_ids]).value_counts()) # count the number of different samples for each patients (01, 02, etc.)

overlap = set(patient_ids) & set(clin["PATIENT_ID"])
#print(len(overlap), len(set(patient_ids)), len(set(clin["PATIENT_ID"]))) # check how many patients are in both datasets (expr and clin)

genes = ["ESR1", "PGR", "ERBB2", "TP53", "BRCA1", "BRCA2", "PTEN"]
sub = expr[expr["Hugo_Symbol"].isin(genes)].copy() # put only rows of interest into a new datafram 'sub'
#print(sub.shape)
#print(sub[["Hugo_Symbol", "Entrez_Gene_Id"]])

sub = sub.drop(columns=["Entrez_Gene_Id"]).set_index("Hugo_Symbol") # remove ID column and set gene names as indexes
sub = sub.T # transpose sub to make tumor samples as rows and genes as columns
#print(sub.shape)
#print(sub.head())

sub = np.log2(sub + 1)
sub.index = [s[:12] for s in sub.index]
#print(sub.head())
#print(sub.describe().loc[["min", "max"]])

#print(clin["PATIENT_ID"].is_unique)

merged = sub.join(clin.set_index("PATIENT_ID")[["er"]], how='inner') # join the sub table with the er column from the clin table (only rows with matching ids are kept)
#print(merged["er"].value_counts())
#print(merged.groupby("er")[["ESR1", "PGR", "ERBB2"]].mean()) # check the mean expression of the three genes for each ER status group

#Info to remember :
# 0 = ER negative , 1 = ER positive
# we have 794 ER+ and 237 ER- (total 1031 samples)
# ER + fraction is 794/1031 = 0.77

#         ESR1        PGR      ERBB2
#er                                 
#0    6.942719   5.322287  12.715364
#1   13.034116  10.054910  13.055019
#dif  6.091397   4.732623   0.339655


##MODELS
#logistic regression module
class LogisticRegresionModule(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.Linear = nn.Linear(n_features, 1)
    def forward(self, x):
        return self.Linear(x)
    
#simple MLP module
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
    

#define features and labels for model
# ALL 7 GENES
##X = merged.drop(columns=["er"]) # features are the gene expression values without the er column ( comment when other in use)

genes = [c for c in merged.columns if c != "er"]  

def run_experiment(drop_genes):

    X = merged.drop(columns=["er"] + drop_genes) # features are the gene expression values without the er column and the dropped genes
    Y = merged["er"].values # labels are the er column values (0 or 1)

    #split data into train and test sets
    x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size= 0.2, random_state = 42, stratify=Y)

    #standerdize features
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    #convert from arrays to tensors
    x_train = torch.tensor(x_train, dtype=torch.float32)
    x_test = torch.tensor(x_test, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1,1)
    y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)


    #define model, loss function, optimizer
    torch.manual_seed(0)
    n_features = x_train.shape[1]
    model = MLPModule(n_features) # number of genes

    criterion = nn.BCEWithLogitsLoss() # binary cross entropy loss with logits
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    #train the model
    n_epochs = 500
    for epoch in range(n_epochs):
        logits = model(x_train)
        loss = criterion(logits, y_train)

        #if epoch == 0:
            #print("Initial loss:", loss.item())

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        #if epoch % 10 == 0:
            #print(f"Epoch {epoch}: loss = {loss.item()}")

    #print("Final loss:", loss.item())


    #evaluate the model
    model.eval()
    with torch.no_grad():
        train_pred = (torch.sigmoid(model(x_train)) > 0.6).float() # prediction for train set
        test_prob = torch.sigmoid(model(x_test)) # probability for test set
        test_pred = (test_prob > 0.5).float() #prediction for test set

    train_acc = (train_pred == y_train).float().mean().item() # accuracy for train set
    test_acc = (test_pred == y_test).float().mean().item() # accuracy for test set
    #print(f"Train accuracy: {train_acc:.3f}")
    #print(f"Test_accuracy: {test_acc:.3f}")

    cm = confusion_matrix(y_test, test_pred) # confusion matrix
    #print(cm)
    #print("Percent ER-negative caught:", cm[0, 0] / cm[0].sum()) # first item divided by sum of first row (total true ER-s)
    #print("Percent ER-positive caught:", cm[1, 1] / cm[1].sum()) # last item divided by sum of second row (total true ER+s)
    neg_caught = cm[0, 0] / cm[0].sum()
    pos_caught = cm[1, 1] / cm[1].sum()
    return test_acc, neg_caught, pos_caught


results3 = []

acc, neg, pos = run_experiment([])
results3.append(("none", "none", "none", acc, neg, pos))

for k in range(1, len(genes)):                  # k = 1, 2, ..., 6
    for dropped in combinations(genes, k):
        dropped = list(dropped)
        kept = [g for g in genes if g not in dropped]
        acc, neg, pos = run_experiment(dropped)
        results3.append((k, ", ".join(dropped), ", ".join(kept), acc, neg, pos))

summary3 = pd.DataFrame(results3, columns=["n_dropped", "dropped", "kept", "test_acc", "er_neg_caught", "er_pos_caught"])
summary3.to_csv("drop_combinations.csv", index=False)
print(summary3.sort_values("er_neg_caught", ascending=False).round(3).to_string())









