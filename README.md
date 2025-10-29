# Credit Card Fraud

Fraudelent detection can prevent millions of dollars losses depending on the size of the business. In consumer banking, a form of fraud that needs to be mitigated is credit card fraud. This repository uses a publicly available [dataset](https://github.com/CapitalOneRecruiting/DS) of card transactions from Capital One to train fraud detection models. The model with the best performance on held-out data correctly identified 57.4% of fraud transactions by using a linear support vector machine (SVM) and balancing the training data using synthetic minority oversampling technique (SMOTE). The notebook `fraud_detection.ipynb` provides rationale, code, and training results that lead to the final model. Future directions include analyzing the false negatives and deriving more features about the account's prior activity.


## Dependencies
To run the notebook, ensure the dependencies are installed. My recommendation is to create a fresh environment, navigate to the directory of this file, and run
```
pip install -r requirements.txt
```

## Data location
The notebook assumes that the card data is in the file `transactions.txt`, and that the file is located in the same directory as the notebook. 