Hate Speech Detection GUI

This project provides a desktop application for classifying text content (tweets/messages) into three categories: Hate Speech, Offensive Language, or Neither. It uses machine learning models (Logistic Regression, Random Forest, and XGBoost) trained on a custom dataset for real-time inference within a simple graphical user interface (GUI) built with tkinter.



Project Overview

The system consists of three main components:
Data: The labeled_data.csv file containing pre-labeled social media text.
Training: The model-train.py script for preprocessing the data and training the three classification models.
Application: The app.py script, which loads the saved models and vectorizer to provide a user interface for classification.


Setup and Installation

Prerequisites
You need Python 3.7+ installed on your system.
1.	Clone or Download
First, ensure all provided files (app.py, model-train.py, labeled_data.csv, and experiment-2-dslb.ipynb) are in the same directory.
2.	Install Dependencies
The project relies on several Python libraries for data processing, machine learning, and GUI development.
Run the following command to install all necessary packages:
pip install pandas scikit-learn xgboost joblib nltk spellchecker tkinter

(Note: tkinter is usually included with standard Python installations, but if you encounter errors, you may need to install it separately depending on your OS.)
3.	Create Model Directory
The training script expects a directory named models to save the trained files.
   mkdir models


Training the Models
The model-train.py script handles data preprocessing (cleaning, tokenization, lemmatization, stop word removal, and spell correction) and trains the three models. It also performs TF-IDF vectorization.
1.	Run the training script: 
⦁	python model-train.py

1.	Output: Upon successful completion, this script will save the following files into the newly created models/ directory:
⦁	vectorizer.pkl (TF-IDF Vectorizer)  
⦁	lr_model.pkl (Logistic Regression Model)  
⦁	rf_model.pkl (Random Forest Model)  
⦁	xgb_model.pkl (XGBoost Model)  


Running the Application
Once the models are trained and saved in the models/ directory, you can launch the desktop application.
Run the application script:
python app.py


Usage:
A GUI window will open.  
Enter the text you want to classify into the text box.  
Select your preferred AI Model (Logistic Regression, Random Forest, or XGBoost).  
Click the "Classify" button.  
The classification result (Hate Speech, Offensive Language, or Neither) will be displayed below.  
Data and Classification Classes  
The system is trained on data classified into the following three categories, which correspond to the model's output:

0 - Hate Speech  
Text containing explicit hate or threats against a group.  
1 - Offensive Language  
Text containing profanity, insults, or general offense.  
2 - Neither
Text that is neither hate speech nor offensive language.  

