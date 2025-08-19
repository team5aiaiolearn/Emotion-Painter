from flask import Flask, render_template, redirect

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')



@app.route('/picasso-talent')
def picasso_talent():
    return redirect('http://localhost:8080')

if __name__ == '__main__':
    app.run(debug=True, port=5001)
