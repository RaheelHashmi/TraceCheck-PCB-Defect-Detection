import json
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from detector import read, proposals, detect, iou, NAMES

ROOT = Path('data/PCBData')


def pairs(split):
    for line in (ROOT / (split+'.txt')).read_text().splitlines():
        image, annotation = line.split()
        base = image.split('.')[0]
        yield ROOT/(base+'_temp.jpg'), ROOT/(base+'_test.jpg'), ROOT/annotation


def examples(split):
    for ref, test, annotation in pairs(split):
        truth = np.loadtxt(annotation, dtype=int, ndmin=2)
        yield read(ref), read(test), truth


def train():
    rows, labels, offsets = [], [], []
    for ref, test, truth in examples('trainval'):
        boxes, features = proposals(ref, test)
        for box, row in zip(boxes, features):
            overlap = iou(box, truth[:,:4])
            target = truth[overlap.argmax()]
            rows.append(row)
            labels.append(target[4] if overlap.max() >= .15 else 0)
            offsets.append(target[:4]-box)
    print(np.bincount(labels), flush=True)
    positive = np.array(labels)>0
    clf = ExtraTreesClassifier(n_estimators=80, class_weight='balanced', random_state=42)
    reg = ExtraTreesRegressor(n_estimators=32, min_samples_leaf=6, random_state=42)
    clf.fit(rows, labels)
    reg.fit(np.array(rows)[positive], np.array(offsets)[positive])
    joblib.dump((clf, reg), 'model.joblib', compress=3)
    return clf, reg


def evaluate(model):
    counts = np.zeros((len(NAMES),3), int)
    times = []
    for ref, test, truth in examples('test'):
        start = perf_counter()
        predictions = detect(model, ref, test)
        times.append(1000*(perf_counter()-start))
        used = set()
        for prediction in predictions:
            label = NAMES.index(prediction['label'])
            overlaps = iou(np.array(prediction['box']), truth[:,:4])
            for j in overlaps.argsort()[::-1]:
                if overlaps[j]>=.5 and j not in used and truth[j,4]==label:
                    used.add(j)
                    counts[label,0] += 1
                    break
            else:
                counts[label,1] += 1
        for j, target in enumerate(truth):
            if j not in used:
                counts[target[4],2] += 1
    report = dict(images=len(times), median_ms=np.median(times), p95_ms=np.percentile(times,95))
    counts[0] = counts.sum(axis=0)
    for name, (tp,fp,fn) in zip(['overall']+NAMES[1:],counts.tolist()):
        report[name] = dict(tp=tp,fp=fp,fn=fn,precision=tp/max(tp+fp,1),
                            recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1))
    Path('metrics.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__ == '__main__':
    evaluate(train())
