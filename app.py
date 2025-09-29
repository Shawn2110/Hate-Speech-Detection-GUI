import tkinter as tk
from tkinter import font
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
from spellchecker import SpellChecker 

spell = SpellChecker()

def correct_spelling(text):
    words = text.split()
    misspelled_words = spell.unknown(words)
    
    corrected_words = []
    for word in words:
        if word in misspelled_words:
            corrected_words.append(spell.correction(word))
        else:
            corrected_words.append(word)
    
    return " ".join(filter(None, corrected_words))

try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('corpora/wordnet.zip')
except LookupError:
    nltk.download('wordnet', quiet=True)

vectorizer = joblib.load('models/vectorizer.pkl')
models = {
    "Logistic Regression": joblib.load('models/lr_model.pkl'),
    "Random Forest": joblib.load('models/rf_model.pkl'),
    "XGBoost": joblib.load('models/xgb_model.pkl')
}
class_map = {0: 'Hate Speech', 1: 'Offensive Language', 2: 'Neither'}

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = re.sub(r'(@[A-Za-z0-9]+)|([^0-9A-Za-z \t])|(\w+:\/\/\S+)', ' ', text)
    text = text.lower()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

THREAT_PATTERNS = [
    r'\bbomb', r'\battack', r'\bkill', r'\bmurder', r'\bterroris',
    r'\bgun', r'\bshoot', r'mass killing', r'\bmassacre'
]
SELF_HARM_PATTERNS = [
    r'\bsuicide', r'\bkill myself', r'\bkilling myself', 
    r'\bwanna die', r'\want to die', r'end my life'
]

def check_for_threats(text):
    for pattern in THREAT_PATTERNS:
        if re.search(pattern, text.lower()):
            return "High Priority Alert: Potential Threat Detected"
    return None

def check_for_self_harm(text):
    for pattern in SELF_HARM_PATTERNS:
        if re.search(pattern, text.lower()):
            return "It sounds like you're going through a tough time. Help is available.\nPlease reach out to a helpline. Aasra (India): +91-9820466726"
    return None

def classify_tweet():
    user_input = text_entry.get("1.0", "end-1c").strip()
    
    if not user_input:
        result_label.config(text="Result: Please enter some text.", fg="#ffcc00")
        return

    corrected_input = correct_spelling(user_input)

    threat_alert = check_for_threats(corrected_input)
    if threat_alert:
        result_label.config(text=threat_alert, fg="#ff00ff")
        return
        
    self_harm_alert = check_for_self_harm(corrected_input)
    if self_harm_alert:
        result_label.config(text=self_harm_alert, fg="#87ceeb")
        return

    selected_model_name = model_choice.get()
    selected_model = models[selected_model_name]
    
    processed_input = preprocess_text(corrected_input)
    input_vector = vectorizer.transform([processed_input])
    prediction = selected_model.predict(input_vector)[0]
    result_category = class_map[prediction]
    
    color_map = {'Hate Speech': '#ff4d4d', 'Offensive Language': '#ff9933', 'Neither': '#33cc33'}
    result_label.config(text=f"Result ({selected_model_name}): {result_category}", fg=color_map[result_category])

window = tk.Tk()
window.title("Content Moderation System")
window.geometry("550x380")
window.configure(bg="#282c34")  

title_font = font.Font(family="Helvetica", size=16, weight="bold")
label_font = font.Font(family="Helvetica", size=12)
result_font = font.Font(family="Helvetica", size=14, weight="bold")
title_label = tk.Label(window, text="Enter Text to Classify", font=title_font, fg="white", bg="#282c34")
title_label.pack(pady=10)
text_entry = tk.Text(window, height=5, width=60, wrap=tk.WORD, font=label_font, bg="#3c4048", fg="white", insertbackground="white", relief=tk.FLAT)
text_entry.pack(pady=10, padx=15)
model_choice = tk.StringVar(value="XGBoost")
radio_frame = tk.Frame(window, bg="#282c34")
radio_frame.pack(pady=5)
tk.Label(radio_frame, text="Choose AI model:", font=label_font, fg="white", bg="#282c34").pack(side=tk.LEFT, padx=5)
for model_name in models.keys():
    tk.Radiobutton(radio_frame, text=model_name, variable=model_choice, value=model_name, font=label_font, bg="#282c34", fg="#cccccc", selectcolor="#3c4048", activebackground="#282c34", activeforeground="white").pack(side=tk.LEFT, padx=5)
classify_button = tk.Button(window, text="Classify", command=classify_tweet, font=label_font, bg="#61afef", fg="white", relief=tk.FLAT, activebackground="#528fc4")
classify_button.pack(pady=15)
result_label = tk.Label(window, text="Result: ", font=result_font, fg="white", bg="#282c34", wraplength=500)
result_label.pack(pady=10, padx=10)

window.mainloop()