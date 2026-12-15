from time import perf_counter
import joblib
from flask import Flask, request, send_file, abort
from detector import detect, read
from train import pairs

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 6_000_000
model = joblib.load('model.joblib')


@app.get('/')
def home():
    return send_file('index.html')


@app.get('/sample/<int:index>/<int:side>')
def sample(index, side):
    if side > 1:
        abort(404)
    try:
        return send_file(list(pairs('test'))[index][side])
    except (IndexError, FileNotFoundError):
        abort(404)


@app.post('/inspect')
def inspect_pair():
    try:
        threshold = float(request.form.get('threshold', .5))
        if not 0 <= threshold <= 1:
            raise ValueError('Invalid threshold')
        ref, test = [read(request.files[k].stream) for k in ('ref','test')]
        start = perf_counter()
        results = detect(model, ref, test, threshold)
        return dict(results=results, ms=round(1000*(perf_counter()-start),1))
    except (ValueError, OSError, KeyError) as error:
        return dict(error=str(error)), 400


if __name__ == '__main__':
    app.run()
