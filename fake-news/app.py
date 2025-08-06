
import re
import nltk
import joblib
from flask import Flask, render_template, request
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

# Initialize Flask app
app = Flask(__name__)

# Load the pre-trained model and vectorizer
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

# Download NLTK stopwords
nltk.download('stopwords')
port_stem = PorterStemmer()

# Define stemming function
def stemming(content):
    content = re.sub('[^a-zA-Z]', ' ', content)  # Remove non-alphabetic characters
    content = content.lower()                    # Convert to lowercase
    content = content.split()                    # Split into words
    content = [port_stem.stem(word) for word in content if word not in stopwords.words('english')]  # Remove stopwords and stem
    return ' '.join(content)                     # Join words back into a single string

# Define home route
@app.route('/')
def home():
    return render_template('index.html')

# Define prediction route
@app.route('/predict', methods=['POST'])
def predict():
    # Get inputs from the form
    title = request.form['title']
    author = request.form['author']
    text = request.form['text']
    
    # Combine author and title
    combined_content = author + ' ' + title
    
    # Apply stemming
    processed_content = stemming(combined_content)
    
    # Transform text using the vectorizer
  
    transformed_input = vectorizer.transform([processed_content])
    
    # Make prediction
    prediction = model.predict(transformed_input)
    
    # Display result
    if prediction[0] == 0:
        result = 'The news is Real'
    else:
        result = 'The news is Fake'
    
    return render_template('index.html', result=result)

# Run the app
if __name__ == '__main__':
    app.run(debug=True)

