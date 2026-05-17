import os
import datetime
import json
import faculty
from flask import Flask , render_template , redirect , request

app = Flask(__name__)

DB_FILE = 'submitted_reviews.json'

def save_review(data):
    if not os.path.exists(DB_FILE):
        reviews = []
    else:
        with open(DB_FILE, 'r') as f:
            try:
                reviews = json.load(f)
            except json.JSONDecodeError:
                reviews = []
    
    reviews.append(data)
    with open(DB_FILE, 'w') as f:
        json.dump(reviews, f, indent=4)

def get_all_reviews():
    if not os.path.exists(DB_FILE):
        return []
    with open(DB_FILE, 'r') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []






@app.route('/')
def display():
    return render_template('index.html')


@app.route('/' , methods=['POST'])
def caption():
    if request.method == 'POST':
        student_name = request.form.get('student_name', '')
        semester = request.form.get('semester', '')
        department = request.form.get('department', '')
        feedback_text = request.form.get('feedback_text', '')

        if not feedback_text.strip():
            return render_template('index.html', error="Please provide some feedback text.")

        # The application now uses a pre-trained MultinomialNB model.
        # We pass the single text input instead of an entire CSV column.
        pos, neu, neg = faculty.predict([feedback_text])

        # Determine overall sentiment
        sentiment = 'neutral'
        if pos > 0: sentiment = 'positive'
        elif neg > 0: sentiment = 'negative'
        
        review_data = {
            'student_name': student_name,
            'semester': semester,
            'department': department,
            'feedback_text': feedback_text,
            'sentiment': sentiment,
            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        }
        
        # Save to DB
        save_review(review_data)

        result = {
            'pos': pos,
            'neu': neu,
            'neg': neg,
            'student_name': student_name,
            'semester': semester,
            'department': department
        }
        
        return render_template('index.html', result=result)
    else:
        return render_template('index.html')

@app.route('/admin')
def admin():
    reviews = get_all_reviews()
    total_reviews = len(reviews)
    
    pos_count = sum(1 for r in reviews if r.get('sentiment') == 'positive')
    neu_count = sum(1 for r in reviews if r.get('sentiment') == 'neutral')
    neg_count = sum(1 for r in reviews if r.get('sentiment') == 'negative')
    
    dept_cse = sum(1 for r in reviews if r.get('department') == 'CSE')
    dept_mech = sum(1 for r in reviews if r.get('department') == 'Mechanical')
    dept_ece = sum(1 for r in reviews if r.get('department') == 'ECE')
    
    stats = {
        'total': total_reviews,
        'positive': pos_count,
        'neutral': neu_count,
        'negative': neg_count,
        'dept_cse': dept_cse,
        'dept_mech': dept_mech,
        'dept_ece': dept_ece
    }
    
    return render_template('admin.html', stats=stats, reviews=reversed(reviews))


if __name__ == '__main__':
    app.run(debug=True)